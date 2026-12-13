"""The OpenAI provider for the LLM agent, through the real SDK with the network stubbed out."""
import json

import pytest

from agentzo.agent_llm import SYSTEM_PROMPT, TOOLS, LLMAgent
from test_agent import new_runtime

openai = pytest.importorskip("openai")


def _client(handler, model="gpt-6-astra", api_key="test-key", **kwargs):
    import httpx2

    from agentzo.agent_openai import OpenAIClient

    seen = []

    def transport(request):
        seen.append(request)
        reply = handler(len(seen), json.loads(request.content) if request.content else None)
        if isinstance(reply, Exception):
            raise reply
        status, payload = reply
        return httpx2.Response(status, json=payload) if isinstance(payload, dict) else httpx2.Response(status, text=payload)

    sdk = openai.OpenAI(api_key=api_key, max_retries=0,
                        http_client=openai.DefaultHttpxClient(transport=httpx2.MockTransport(transport)))
    return OpenAIClient(model, client=sdk, **kwargs), seen


def _response(output, status="completed", model="gpt-6-astra-2026-09-30", usage=(1200, 80), **extra):
    return {"id": "resp_01", "object": "response", "created_at": 1790000000, "model": model, "status": status,
            "output": output, "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
            "error": None, "incomplete_details": None,
            "usage": {"input_tokens": usage[0], "output_tokens": usage[1], "total_tokens": sum(usage),
                      "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 0}},
            **extra}


def _text(text):
    return {"type": "message", "id": "msg_01", "role": "assistant", "status": "completed",
            "content": [{"type": "output_text", "text": text, "annotations": []}]}


def _call(call_id, name, arguments):
    return {"type": "function_call", "id": f"fc_{call_id}", "call_id": call_id, "name": name,
            "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments), "status": "completed"}


REASONING = {"type": "reasoning", "id": "rs_01", "summary": [], "encrypted_content": "enc-abc"}


def test_openai_requests_have_the_right_shape_and_echo_reasoning_and_calls():
    def handler(n, body):
        if n == 1:
            return 200, _response([REASONING, _call("call_1", "configure", {"optimizer": {"population": 3}, "why": "w"}),
                                   _call("call_2", "configure", {"optimizer": {"population": 12}, "why": "w"}),
                                   _call("call_3", "commit", {})])
        return 200, _response([_text("Raised the population to 12.")])

    client, seen = _client(handler, effort="medium")
    rt, _ = new_runtime()
    agent = LLMAgent(client)
    agent.act(rt.call, 0)
    assert rt.cfg.population == 12 and not rt.has_pending
    assert agent.note == "Raised the population to 12." and agent.tokens_used == 2 * 1280
    assert agent.last_turn["models"] == ["gpt-6-astra-2026-09-30"]

    first, second = (json.loads(r.content) for r in seen)
    assert seen[0].url.path == "/v1/responses"
    assert first["model"] == "gpt-6-astra" and first["max_output_tokens"] == 16000
    assert first["instructions"] == agent.last_system and first["reasoning"] == {"effort": "medium"}
    assert first["store"] is False and first["include"] == ["reasoning.encrypted_content"]
    assert [t["name"] for t in first["tools"]] == [t["name"] for t in TOOLS]
    assert all(t["type"] == "function" and t["parameters"] == s["input_schema"] for t, s in zip(first["tools"], TOOLS))
    assert first["input"] == [{"role": "user", "content": first["input"][0]["content"]}]
    assert json.loads(first["input"][0]["content"])["iteration"] == 0  # the snapshot

    items = second["input"]
    assert items[1] == REASONING  # passed back with its encrypted content, so the model keeps its reasoning
    assert [i["call_id"] for i in items if i.get("type") == "function_call"] == ["call_1", "call_2", "call_3"]
    outputs = [i for i in items if i.get("type") == "function_call_output"]
    assert [o["call_id"] for o in outputs] == ["call_1", "call_2", "call_3"]
    # population 3 is invalid (below 4, and odd): refused, and the model is told
    assert json.loads(outputs[0]["output"])["ok"] is False
    assert json.loads(outputs[2]["output"])["committed"] == {"optimizer": True, "edits": 0}


def test_arguments_that_are_not_a_json_object_are_reported_to_the_model_not_raised():
    def handler(n, body):
        if n == 1:
            return 200, _response([_call("call_1", "inspect", "{not json"), _call("call_2", "inspect", "[1, 2]")])
        return 200, _response([_text("Noted.")])

    client, seen = _client(handler)
    rt, _ = new_runtime()
    agent = LLMAgent(client)
    agent.act(rt.call, 0)
    outputs = [i for i in json.loads(seen[1].content)["input"] if i.get("type") == "function_call_output"]
    assert [json.loads(o["output"])["error"] for o in outputs] == ["arguments must be a JSON object"] * 2
    assert agent.note == "Noted."


def test_openai_failures_become_abandoned_turns_and_are_still_billed():
    import httpx2

    error = {"error": {"message": "nope", "type": "x", "code": None, "param": None}}
    refusal = _response([{"type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
                          "content": [{"type": "refusal", "refusal": "I can't help with that."}]}], usage=(900, 5))
    for reply, expect, tokens in [
        ((200, refusal), "declined the request: I can't help with that.", 905),
        ((200, _response([_text("cut")], status="incomplete", usage=(12000, 16000),
                         incomplete_details={"reason": "max_output_tokens"})), "cut off at max_output_tokens", 28000),
        ((200, _response([], status="incomplete", usage=(900, 0), incomplete_details={"reason": "content_filter"})),
         "declined the request (content_filter)", 900),
        ((200, _response([], status="failed", usage=(900, 0),
                         error={"code": "server_error", "message": "boom"})), "failed (server_error: boom)", 900),
        ((429, error), "rate limited", 0),
        ((500, error), "API error 500", 0),
        ((400, error), "API error 400", 0),
        (httpx2.ConnectError("no route to host"), "could not reach the API", 0),
        ((200, "<html>Please sign in to the hotel wifi</html>"), "not a response", 0),
        ((200, {"hello": "world"}), "not a response", 0),
    ]:
        client, _ = _client(lambda n, body: reply)
        rt, _ = new_runtime()
        agent = LLMAgent(client)
        agent.act(rt.call, 0)
        assert expect in agent.last_turn["failed"], (reply, agent.last_turn)
        assert agent.tokens_used == tokens and agent.last_turn["tokens"] == tokens


def test_openai_preflight_checks_key_and_model_before_anything_is_loaded(monkeypatch):
    from agentzo.agent_openai import OpenAIClient

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(Exception):  # the SDK refuses to build a client without a key
        OpenAIClient("gpt-6-astra")

    model = {"id": "gpt-6-astra", "object": "model", "created": 1790000000, "owned_by": "openai"}
    ok, seen = _client(lambda n, body: (200, model))
    ok.preflight()
    assert seen[0].method == "GET" and seen[0].url.path == "/v1/models/gpt-6-astra"
    error = {"error": {"message": "nope", "type": "x", "code": None, "param": None}}
    for status, expect in [(401, "rejected the credentials"), (404, "does not know the model")]:
        with pytest.raises(RuntimeError, match=expect):
            _client(lambda n, body: (status, error))[0].preflight()


def test_the_cli_picks_the_provider_and_its_default_model(monkeypatch):
    from agentzo import cli

    built = {}

    class Fake:
        def __init__(self, model, **kwargs):
            built.update(cls=type(self).__name__, model=model, **kwargs)

        def preflight(self):
            pass

    import agentzo.agent_anthropic as anthropic_mod
    import agentzo.agent_openai as openai_mod
    monkeypatch.setattr(openai_mod, "OpenAIClient", type("OpenAIClient", (Fake,), {}))
    monkeypatch.setattr(anthropic_mod, "AnthropicClient", type("AnthropicClient", (Fake,), {}))

    def settings(*flags):
        return cli._settings(cli._parser().parse_args(["toy", "--agent", "llm", *flags]), {})

    for flags, cls, model in [((), "AnthropicClient", "claude-fable-5-2"),
                              (("--agent-provider", "openai"), "OpenAIClient", "gpt-6-astra"),
                              (("--agent-provider", "openai", "--agent-model", "gpt-6.1-sol"), "OpenAIClient",
                               "gpt-6.1-sol")]:
        built.clear()
        agent = cli._controller(settings(*flags))
        assert isinstance(agent, LLMAgent) and built["cls"] == cls and built["model"] == model

    # a journal that records no provider resumes with the model it recorded
    old = {"agent": "llm", "agent_model": "claude-fable-5-2"}
    args = cli._parser().parse_args(["toy", "--resume", "--run-dir", "x"])
    assert cli._settings(args, old)["agent_model"] == "claude-fable-5-2"
    # a resumed run may switch provider (journaled by main), and then gets that provider's default model
    switched = cli._settings(cli._parser().parse_args(["toy", "--resume", "--run-dir", "x", "--agent-provider", "openai"]),
                             {**old, "agent_provider": "anthropic"})
    assert (switched["agent_provider"], switched["agent_model"]) == ("openai", "gpt-6-astra")
