"""The headless Claude Code provider, against a stand-in `claude` executable that replays scripted results."""
import json
import shlex
import sys
import time
from pathlib import Path

import pytest

from agentzo.agent_claude_code import ClaudeCodeClient, _parse_reply
from agentzo.agent_llm import AgentStop, LLMAgent
from test_agent import new_runtime

FAKE = '''#!/bin/sh
exec {python} - "$@" <<'PY'
import json, os, sys
from pathlib import Path
state = Path(os.environ["FAKE_CLAUDE_DIR"])
if sys.argv[1:3] == ["auth", "status"]:
    method = os.environ.get("FAKE_AUTH", "oauth_token")
    print(json.dumps({{"authMethod": method}})); sys.exit(0 if method != "none" else 1)
n = len(list(state.glob("call_*.json")))
(state / f"call_{{n}}.json").write_text(json.dumps({{"argv": sys.argv[1:], "cwd": os.getcwd(),
    "env": {{k: os.environ.get(k) for k in ("ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN",
                                           "CLAUDE_CODE_DISABLE_CLAUDE_MDS", "CLAUDE_CODE_MAX_OUTPUT_TOKENS")}}}}))
out = json.loads((state / "script.json").read_text())[n]
print(json.dumps(out))
sys.exit(1 if out.get("is_error") else 0)
PY
'''


def result(calls=(), note="", explanation="", usage=(1000, 4000, 500, 200), fence=False, structured=True, **extra):
    reply = {"explanation": explanation, "note": note,
             "calls": [{"name": n, "arguments_json": json.dumps(a), "why": f"because {n}"} for n, a in calls]}
    text = json.dumps(reply)
    if fence:
        text = "```json\n" + text + "\n```"
    fresh, cached, written, out = usage
    return {"type": "result", "subtype": "success", "is_error": False, "result": text, "session_id": "sess-1",
            **({"structured_output": reply} if structured else {}),
            "num_turns": 2, "usage": {"input_tokens": fresh, "cache_read_input_tokens": cached,
                                      "cache_creation_input_tokens": written, "output_tokens": out},
            "modelUsage": {"claude-opus-5-5": {}}, "total_cost_usd": 0.01, **extra}


@pytest.fixture
def claude(tmp_path, monkeypatch):
    binary = tmp_path / "claude"
    binary.write_text(FAKE.format(python=shlex.quote(sys.executable)))
    binary.chmod(0o755)
    monkeypatch.setenv("FAKE_CLAUDE_DIR", str(tmp_path))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-would-outrank-the-subscription")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "oauth-token")
    monkeypatch.delenv("AGENTZO_CLAUDE_TOKEN_FILES", raising=False)
    monkeypatch.delenv("AGENTZO_CLAUDE_LIMIT_WAIT_H", raising=False)

    def make(*replies, **kwargs):
        (tmp_path / "script.json").write_text(json.dumps(list(replies)))
        return ClaudeCodeClient("claude-opus-5-5", effort="high", binary=str(binary), **kwargs)

    def calls():
        return [json.loads((tmp_path / f"call_{i}.json").read_text())
                for i in range(len(list(tmp_path.glob("call_*.json"))))]

    return make, calls


def test_a_turn_runs_our_operations_with_claude_codes_tools_off(claude):
    make, calls = claude
    client = make(result([("configure", {"optimizer": {"population": 12}}), ("commit", {})],
                         explanation="Raise the population."),
                  result(note="Raised the population to 12.", fence=True, structured=False))
    rt, _ = new_runtime()
    agent = LLMAgent(client)
    agent.act(rt.call, 0)
    assert rt.cfg.population == 12 and agent.note == "Raised the population to 12."
    usage = agent.last_turn["usage"]
    assert agent.tokens_used == 2 * 5700 and usage["cached"] == 2 * 4000 and usage["cache_write"] == 2 * 500
    assert agent.last_turn["models"] == ["claude-opus-5-5"]

    first, second = calls()
    argv = first["argv"]
    assert argv[0] == "-p" and argv[argv.index("--output-format") + 1] == "json"
    assert argv[argv.index("--tools") + 1] == "" and "--disallowedTools" not in argv  # it would deny StructuredOutput
    schema = json.loads(argv[argv.index("--json-schema") + 1])
    assert schema["required"] == ["explanation", "calls", "note"] and argv[argv.index("--max-turns") + 1] == "4"
    for flag in ("--strict-mcp-config", "--safe-mode", "--system-prompt-file"):
        assert flag in argv
    assert argv[argv.index("--model") + 1] == "claude-opus-5-5" and argv[argv.index("--effort") + 1] == "high"
    assert "--resume" not in argv and second["argv"][second["argv"].index("--resume") + 1] == "sess-1"
    assert "--fork-session" in second["argv"]
    assert "--tools" in second["argv"]  # a resumed request does not keep its tool flags, so they are passed again
    assert list(Path(first["cwd"]).iterdir()) == []
    assert first["env"]["ANTHROPIC_API_KEY"] is None and first["env"]["CLAUDE_CODE_OAUTH_TOKEN"] == "oauth-token"
    assert first["env"]["CLAUDE_CODE_DISABLE_CLAUDE_MDS"] == "1"
    system = Path(argv[argv.index("--system-prompt-file") + 1]).read_text()
    assert "How to call your tools" in system and "nothing else" in system
    results = json.loads(second["argv"][1].split("\n", 1)[1])
    assert [r["result"]["ok"] for r in results] == [True, True]


@pytest.mark.parametrize("bad, expect", [
    ({**result(), "is_error": True, "subtype": "success", "result": "You've hit your weekly limit · resets Mon"},
     "weekly limit"),
    ({**result(), "subtype": "error_max_turns", "result": ""}, "error_max_turns"),
    ({**result(), "permission_denials": [{"tool_name": "Bash"}]}, "own tools"),
    ({**result(structured=False), "result": "I think we should raise sigma."}, "reply format"),
])
def test_failures_and_tool_use_abandon_the_turn(claude, bad, expect):
    make, _ = claude
    agent = LLMAgent(make(bad, limit_wait_hours=0), max_failed_turns=None)  # 0: a usage limit fails the turn
    rt, _ = new_runtime()
    agent.act(rt.call, 0)
    assert expect in agent.last_turn["failed"] and rt.cfg == new_runtime()[0].cfg
    usage = agent.last_turn["usage"]  # the failed request was billed, and is counted
    assert usage["requests"] == 1 and usage["cached"] == 4000 and agent.last_turn["tokens"] == 5700


def test_a_reply_after_a_call_to_a_name_that_is_not_a_tool_is_kept(claude):
    # A call to `notes` as a Claude Code tool is answered "No such tool"; the reply that follows is kept
    make, calls = claude
    client = make(result([("notes", {"text": "keep alpha"})], note="Kept everything.", num_turns=3))
    agent = LLMAgent(client)
    agent.act(new_runtime()[0].call, 0)
    assert "failed" not in agent.last_turn and agent.note == "Kept everything."
    assert "extra loop turn" in agent.last_transcript["steps"][0]["reasoning"]
    argv = calls()[0]["argv"]
    assert argv[argv.index("--max-turns") + 1] == "4"


def test_preflight_requires_a_subscription_sign_in(claude, monkeypatch):
    make, _ = claude
    make().preflight()  # oauth_token: fine (and the API key is kept out of the check too)
    for method in ("none", "api_key"):
        monkeypatch.setenv("FAKE_AUTH", method)
        with pytest.raises(RuntimeError, match="setup-token"):
            make().preflight()


def test_max_tokens_reaches_the_cli_and_replies_parse_with_stray_text(claude):
    make, calls = claude
    agent = LLMAgent(make(result(note="kept everything"), max_tokens=12000))
    agent.act(new_runtime()[0].call, 0)
    assert calls()[0]["env"]["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "12000"
    assert _parse_reply('Here it is: {"calls": [], "note": "n", "explanation": ""} done')["note"] == "n"


LIMITED = {**result(), "is_error": True, "result": "You've hit your 5-hour limit · resets 3am (America/New_York)",
           "session_id": "sess-limited"}


@pytest.fixture
def tokens(tmp_path):
    files = []
    for name in ("a", "b"):
        (tmp_path / f"token_{name}").write_text(f"tok-{name}\n")
        files.append(str(tmp_path / f"token_{name}"))
    return files


def test_a_usage_limit_moves_the_run_to_the_next_token_and_sends_the_request_again(claude, tokens):
    make, calls = claude
    client = make(result([("configure", {"optimizer": {"population": 12}}), ("commit", {})]),
                  LIMITED, result(note="Raised the population."), result(note="Kept it."), token_files=tokens)
    rt, _ = new_runtime()
    agent = LLMAgent(client)
    agent.act(rt.call, 0)
    assert rt.cfg.population == 12 and agent.note == "Raised the population."
    assert agent.last_turn["token_switches"] == 1 and "failed" not in agent.last_turn
    first, limited, retry = calls()
    assert [c["env"]["CLAUDE_CODE_OAUTH_TOKEN"] for c in (first, limited, retry)] == ["tok-a", "tok-a", "tok-b"]
    assert retry["argv"][1] == limited["argv"][1]  # the same message, again
    # from the last good reply, not from the session the limited request wrote its message and error into
    assert retry["argv"][retry["argv"].index("--resume") + 1] == "sess-1" and "--fork-session" in retry["argv"]
    agent.act(rt.call, 1)  # the run stays on the second token
    assert calls()[3]["env"]["CLAUDE_CODE_OAUTH_TOKEN"] == "tok-b" and "token_switches" not in agent.last_turn


def test_with_every_token_limited_the_turn_waits_and_the_wait_is_not_counted(claude, tokens):
    make, calls = claude
    client = make(LIMITED, LIMITED, LIMITED, result(note="Kept everything."), token_files=tokens, limit_poll=0.2)
    agent = LLMAgent(client)
    act = new_runtime()[0].call
    started = time.perf_counter()
    agent.act(act, 0)
    elapsed = time.perf_counter() - started
    turn = agent.last_turn
    assert "failed" not in turn and agent.note == "Kept everything." and turn["paused_seconds"] >= 0.2
    # the turn's time leaves the wait out
    assert turn["seconds"] <= elapsed - turn["paused_seconds"] + 0.1 and turn["model_seconds"] <= turn["seconds"]
    # a, b (both limited), the wait, then from the token in use: b (limited again), a
    assert [c["env"]["CLAUDE_CODE_OAUTH_TOKEN"] for c in calls()] == ["tok-a", "tok-b", "tok-b", "tok-a"]


def test_a_limit_that_outlasts_the_wait_stops_the_run(claude):
    make, _ = claude
    client = make(*[LIMITED] * 10, limit_wait_hours=0.1 / 3600, limit_poll=0.05)  # one token, a 0.1 s wait
    agent = LLMAgent(client, max_failed_turns=None)
    with pytest.raises(AgentStop, match="usage limit"):
        agent.act(new_runtime()[0].call, 0)
    assert "5-hour limit" in agent.last_turn["stopped"] and agent.last_turn["paused_seconds"] >= 0.1


def test_without_waiting_the_turn_fails_once_every_token_is_limited(claude, tokens):
    make, calls = claude
    agent = LLMAgent(make(LIMITED, LIMITED, token_files=tokens, limit_wait_hours=0), max_failed_turns=None)
    agent.act(new_runtime()[0].call, 0)
    assert "5-hour limit" in agent.last_turn["failed"] and len(calls()) == 2


def test_preflight_checks_every_token_and_the_files_come_from_the_environment(claude, tokens, monkeypatch, tmp_path):
    make, calls = claude
    monkeypatch.setenv("AGENTZO_CLAUDE_TOKEN_FILES", ":".join(tokens))
    monkeypatch.setenv("AGENTZO_CLAUDE_LIMIT_WAIT_H", "2.5")
    client = make()
    assert client.token_files == tokens and client.limit_wait_hours == 2.5
    client.preflight()
    assert client.active == 0
    (tmp_path / "token_b").write_text("")
    with pytest.raises(RuntimeError, match="token file 2 .* is empty"):
        make().preflight()


def test_the_cli_offers_the_provider_with_opus_by_default(monkeypatch):
    from agentzo import cli

    s = cli._settings(cli._parser().parse_args(["toy", "--agent", "llm", "--agent-provider", "claude-code"]), {})
    assert (s["agent_provider"], s["agent_model"]) == ("claude-code", "claude-opus-5-5")
