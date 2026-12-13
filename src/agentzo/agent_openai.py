"""OpenAI models as the agent's model, through the OpenAI SDK's Responses API (`pip install openai`).

The tool loop lives in agent_llm.py, since the tools run against the local training process; this module turns
one step of that loop into one Responses API request.

Each request sets `store=False` and resends the conversation so far in the current turn, including any
encrypted reasoning returned by the API.

Tested against the SDK with the network stubbed; not run against the live API. The default model id is the Codex
provider's and was not checked against the API's model list; preflight() checks it before anything is loaded.
"""
from __future__ import annotations

import json

from .agent_llm import AgentTurnError, Reply, ToolCall, ToolResult

DEFAULT_MODEL = "gpt-6-astra"


def function_tools(tools: list[dict]) -> list[dict]:
    """agent_llm's tool definitions ({name, description, input_schema}) as Responses API function tools."""
    return [{"type": "function", "name": t["name"], "description": t.get("description", ""),
             "parameters": t["input_schema"], "strict": False} for t in tools]


class OpenAIClient:
    def __init__(self, model: str = DEFAULT_MODEL, *, effort: str | None = None, max_tokens: int = 16000,
                 client=None):
        """
        model       any Responses API model id the account can call (preflight() checks)
        effort      reasoning effort ("low" ... "max"); None leaves the model's default
        max_tokens  ceiling of one reply, reasoning included (`max_output_tokens`); a reply cut off at it
                    abandons the turn
        client      an `openai.OpenAI`; by default one is created, reading OPENAI_API_KEY (and OPENAI_BASE_URL,
                    OPENAI_ORG_ID, OPENAI_PROJECT_ID) from the environment
        """
        import openai

        self.openai = openai
        self.client = client or openai.OpenAI()
        self.model, self.effort, self.max_tokens = model, effort, max_tokens

    def preflight(self) -> None:
        """Look up the model ID to verify API access before loading the training model."""
        openai = self.openai
        try:
            self.client.models.retrieve(self.model)
        except openai.AuthenticationError as e:
            raise RuntimeError(f"the OpenAI API rejected the credentials: {e.message}") from e
        except openai.NotFoundError as e:
            raise RuntimeError(f"the OpenAI API does not know the model {self.model!r}, or this key cannot use it") from e
        except openai.APIStatusError as e:
            raise RuntimeError(f"the OpenAI API answered {e.status_code}: {e.message}") from e
        except openai.APIConnectionError as e:
            raise RuntimeError(f"could not reach the OpenAI API: {e}") from e
        except Exception as e:  # anything else (a missing key already fails earlier, when __init__ builds the client)
            raise RuntimeError(f"could not call the OpenAI API ({type(e).__name__}: {e}). "
                               "Set OPENAI_API_KEY.") from e

    def start(self, system: str, tools: list[dict]) -> "_Conversation":
        return _Conversation(self, system, function_tools(tools))


class _Conversation:
    def __init__(self, owner: OpenAIClient, system: str, tools: list[dict]):
        self.owner, self.system, self.tools = owner, system, tools
        self.items: list[dict] = []  # the turn so far, re-sent with every request (store=False)

    def send(self, *, user: str | None = None, tool_results: list[ToolResult] | None = None) -> Reply:
        owner, openai = self.owner, self.owner.openai
        if user is not None:
            self.items.append({"role": "user", "content": user})
        else:
            # The Responses API has no error flag on a function result; the JSON itself says {"ok": false, ...}.
            self.items += [{"type": "function_call_output", "call_id": r.id, "output": r.content}
                           for r in tool_results or []]

        request = {"model": owner.model, "instructions": self.system, "input": self.items, "tools": self.tools,
                   "max_output_tokens": owner.max_tokens, "store": False,
                   "include": ["reasoning.encrypted_content"]}
        if owner.effort:
            request["reasoning"] = {"effort": owner.effort}
        try:
            response = owner.client.responses.create(**request)
        except openai.RateLimitError as e:
            raise AgentTurnError(f"rate limited after the SDK's retries: {e.message}") from e
        except openai.APIStatusError as e:
            raise AgentTurnError(f"API error {e.status_code}: {e.message}") from e
        except openai.APIConnectionError as e:
            raise AgentTurnError(f"could not reach the API: {e}") from e
        except Exception as e:  # e.g. no credentials, or a reply the SDK could not parse
            raise AgentTurnError(f"the request failed before a reply was read ({type(e).__name__}: {e})") from e

        try:
            usage = response.usage
            tokens_in, tokens_out = int(usage.input_tokens), int(usage.output_tokens)  # cached and reasoning included
            status, output = response.status, list(response.output)
            texts, refusals, calls = [], [], []
            for item in output:
                if item.type == "message":
                    for part in item.content:
                        if part.type == "output_text":
                            texts.append(part.text)
                        elif part.type == "refusal":
                            refusals.append(part.refusal)
                elif item.type == "function_call":
                    calls.append(ToolCall(item.call_id, item.name, _arguments(item.arguments)))
            echoed = [item.model_dump(mode="json", exclude_none=True, by_alias=True) for item in output]
        except (AttributeError, TypeError, ValueError) as e:
            raise AgentTurnError("the API returned something that is not a response (a proxy or login page in the "
                                 f"way?): {type(e).__name__}: {e}") from e

        billed = tokens_in + tokens_out  # a refused, failed or truncated reply is billed all the same
        if status == "incomplete":
            reason = getattr(response.incomplete_details, "reason", None)
            if reason == "max_output_tokens":
                raise AgentTurnError(f"the reply was cut off at max_output_tokens={owner.max_tokens}", tokens=billed)
            if reason == "content_filter":
                raise AgentTurnError("the model declined the request (content_filter)", tokens=billed)
            raise AgentTurnError(f"the reply is incomplete ({reason})", tokens=billed)
        if status == "failed":
            error = response.error
            raise AgentTurnError(f"the response failed ({getattr(error, 'code', None)}: "
                                 f"{getattr(error, 'message', None)})", tokens=billed)
        if refusals and not calls:
            raise AgentTurnError(f"the model declined the request: {' '.join(refusals)[:300]}", tokens=billed)

        # Pass the output back exactly as received, reasoning items (with their encrypted content) included.
        self.items += echoed
        details = getattr(usage, "input_tokens_details", None)
        return Reply(text="".join(texts), tool_calls=calls, input_tokens=tokens_in, output_tokens=tokens_out,
                     model=response.model, cached_tokens=int(getattr(details, "cached_tokens", 0) or 0))


def _arguments(raw: str):
    """A function call's arguments, parsed where possible. Anything but a JSON object is passed on, and the runtime
    reports it to the model as a bad request instead of failing the turn."""
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return raw
