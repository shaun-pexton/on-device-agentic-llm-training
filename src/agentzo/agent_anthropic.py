"""Claude as the agent's model, through the Anthropic SDK (`pip install anthropic`).

The tool loop lives in agent_llm.py, since the tools run against the local training process; this module turns
one step of that loop into one Messages API request.

Tested against the SDK with the network stubbed; not run against the live API.
"""
from __future__ import annotations

from .agent_llm import AgentTurnError, Reply, ToolCall, ToolResult

# Models on which a safety classifier may decline a request, and for which the API can re-run a
# declined request on another model inside the same call.
_SERVER_FALLBACK = ("claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5")
_FALLBACK_BETA = "server-side-fallback-2026-07-01"


class AnthropicClient:
    def __init__(self, model: str = "claude-fable-5-2", *, effort: str | None = None, max_tokens: int = 16000,
                 fallbacks: bool | None = None, client=None):
        """
        model       any current Claude model id
        effort      "low" | "medium" | "high" | "xhigh" | "max"; None leaves the model's default. Thinking is
                    adaptive, the only mode Fable 5.2 accepts
        max_tokens  ceiling of one reply, thinking included; a reply cut off at it abandons the turn
        fallbacks   let the API answer with another model when this one declines (default: on where supported).
                    Each turn records the models that answered (`models`), so such turns can be excluded
        client      an `anthropic.Anthropic`; by default one is created with credentials from ANTHROPIC_API_KEY
                    or an `ant auth login` profile
        """
        import anthropic

        self.anthropic = anthropic
        self.client = client or anthropic.Anthropic()
        self.model, self.effort, self.max_tokens = model, effort, max_tokens
        self.fallbacks = model in _SERVER_FALLBACK if fallbacks is None else fallbacks

    def preflight(self) -> None:
        """Look up the model ID to verify API access before loading the training model."""
        anthropic = self.anthropic
        try:
            self.client.models.retrieve(self.model)
        except anthropic.AuthenticationError as e:
            raise RuntimeError(f"the Anthropic API rejected the credentials: {e.message}") from e
        except anthropic.NotFoundError as e:
            raise RuntimeError(f"the Anthropic API does not know the model {self.model!r}") from e
        except anthropic.APIStatusError as e:
            raise RuntimeError(f"the Anthropic API answered {e.status_code}: {e.message}") from e
        except anthropic.APIConnectionError as e:
            raise RuntimeError(f"could not reach the Anthropic API: {e}") from e
        except Exception as e:  # the SDK raises a plain TypeError when it finds no credentials at all
            raise RuntimeError(f"could not call the Anthropic API ({type(e).__name__}: {e}). "
                               "Set ANTHROPIC_API_KEY or run `ant auth login`.") from e

    def start(self, system: str, tools: list[dict]) -> "_Conversation":
        return _Conversation(self, system, tools)


class _Conversation:
    def __init__(self, owner: AnthropicClient, system: str, tools: list[dict]):
        self.owner, self.system, self.tools = owner, system, tools
        self.messages: list[dict] = []  # append-only: thinking blocks stay valid only in an unedited history

    def send(self, *, user: str | None = None, tool_results: list[ToolResult] | None = None) -> Reply:
        owner, anthropic = self.owner, self.owner.anthropic
        if user is not None:
            self.messages.append({"role": "user", "content": user})
        else:
            # every result of one assistant message goes back in a single user message
            self.messages.append({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": r.id, "content": r.content, **({"is_error": True} if r.is_error else {})}
                for r in tool_results or []]})

        # Automatic prompt caching: each request of a turn re-sends the conversation so far, which is then
        # read from the cache (about a tenth of the input price) instead of billed in full.
        request = {"model": owner.model, "max_tokens": owner.max_tokens, "system": self.system,
                   "tools": self.tools, "messages": self.messages, "cache_control": {"type": "ephemeral"}}
        if owner.effort:
            request["output_config"] = {"effort": owner.effort}
        try:
            if owner.fallbacks:
                response = owner.client.beta.messages.create(**request, betas=[_FALLBACK_BETA], fallbacks="default")
            else:
                response = owner.client.messages.create(**request)
        except anthropic.RateLimitError as e:
            raise AgentTurnError(f"rate limited after the SDK's retries: {e.message}") from e
        except anthropic.APIStatusError as e:
            raise AgentTurnError(f"API error {e.status_code}: {e.message}") from e
        except anthropic.APIConnectionError as e:
            raise AgentTurnError(f"could not reach the API: {e}") from e
        except Exception as e:  # e.g. no credentials, or a reply the SDK could not parse
            raise AgentTurnError(f"the request failed before a reply was read ({type(e).__name__}: {e})") from e

        try:
            usage = response.usage
            tokens_in = (usage.input_tokens + (getattr(usage, "cache_read_input_tokens", 0) or 0)
                         + (getattr(usage, "cache_creation_input_tokens", 0) or 0))
            tokens_out = usage.output_tokens
            stop, content = response.stop_reason, list(response.content)
            text = "".join(b.text for b in content if b.type == "text")
            calls = [ToolCall(b.id, b.name, dict(b.input)) for b in content if b.type == "tool_use"]
        except (AttributeError, TypeError, ValueError) as e:
            raise AgentTurnError("the API returned something that is not a message (a proxy or login page in the "
                                 f"way?): {type(e).__name__}: {e}") from e

        billed = tokens_in + tokens_out  # a refused or truncated reply is billed all the same
        if stop == "refusal":
            details = getattr(response, "stop_details", None)
            raise AgentTurnError(f"the model declined the request (category: {getattr(details, 'category', None)})",
                                 tokens=billed)
        if stop == "max_tokens":
            raise AgentTurnError(f"the reply was cut off at max_tokens={owner.max_tokens}", tokens=billed)

        # Pass the content back exactly as received, thinking blocks included.
        self.messages.append({"role": "assistant", "content": response.content})
        return Reply(text=text, tool_calls=calls, input_tokens=tokens_in, output_tokens=tokens_out,
                     model=response.model, cached_tokens=getattr(usage, "cache_read_input_tokens", 0) or 0,
                     cache_write_tokens=getattr(usage, "cache_creation_input_tokens", 0) or 0)
