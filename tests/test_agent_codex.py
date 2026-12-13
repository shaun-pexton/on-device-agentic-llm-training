"""The Codex CLI provider, against a stand-in `codex` executable that replays scripted event streams."""
import json
import shlex
import sys

import pytest

from agentzo.agent_codex import DISABLED_FEATURES, CodexClient
from agentzo.agent_llm import LLMAgent
from test_agent import new_runtime

FAKE = '''#!/bin/sh
exec {python} - "$@" <<'PY'
import json, os, sys
from pathlib import Path
state = Path(os.environ["FAKE_CODEX_DIR"])
if sys.argv[1:3] == ["login", "status"]:
    print(os.environ.get("FAKE_LOGIN", "Logged in using ChatGPT")); sys.exit(0)
n = len(list(state.glob("call_*.json")))
(state / f"call_{{n}}.json").write_text(json.dumps({{"argv": sys.argv[1:], "cwd": os.getcwd()}}))
for line in json.loads((state / "script.json").read_text())[n]:
    print(json.dumps(line))
PY
'''


def reply(calls=(), note="", usage=(6000, 200), explanation="", thinking="..."):
    text = json.dumps({"explanation": explanation,
                       "calls": [{"name": n, "arguments_json": json.dumps(a) if not isinstance(a, str) else a,
                                  "why": f"because {n}"} for n, a in calls], "note": note})
    return [{"type": "thread.started", "thread_id": "thread-1"}, {"type": "turn.started"},
            {"type": "item.completed", "item": {"id": "r", "type": "reasoning", "text": thinking}},
            {"type": "item.completed", "item": {"id": "m", "type": "agent_message", "text": text}},
            {"type": "turn.completed", "usage": {"input_tokens": usage[0], "cached_input_tokens": 0,
                                                 "output_tokens": usage[1], "reasoning_output_tokens": 0}}]


@pytest.fixture
def codex(tmp_path, monkeypatch):
    binary = tmp_path / "codex"
    binary.write_text(FAKE.format(python=shlex.quote(sys.executable)))
    binary.chmod(0o755)
    monkeypatch.setenv("FAKE_CODEX_DIR", str(tmp_path))

    def make(*replies, **kwargs):
        (tmp_path / "script.json").write_text(json.dumps(list(replies)))
        return CodexClient("gpt-6-astra", effort="high", binary=str(binary), codex_home=str(tmp_path / "home"),
                           **kwargs)

    def calls():
        return [json.loads((tmp_path / f"call_{i}.json").read_text())
                for i in range(len(list(tmp_path.glob("call_*.json"))))]

    return make, calls


def test_a_codex_turn_runs_our_operations_and_keeps_codex_tools_off(codex):
    make, calls = codex
    client = make(reply([("configure", {"optimizer": {"population": 12}}), ("commit", {})]),
                  reply(note="Raised the population to 12."))
    rt, _ = new_runtime()
    agent = LLMAgent(client)
    agent.act(rt.call, 0)
    assert rt.cfg.population == 12 and agent.note == "Raised the population to 12."
    assert agent.tokens_used == 2 * 6200 and agent.last_turn["models"] == ["gpt-6-astra"]

    first, second = calls()
    argv = first["argv"]
    assert argv[:2] == ["exec", "--json"] and "resume" not in argv
    assert second["argv"][:3] == ["exec", "resume", "thread-1"]  # the same conversation continues
    for flag in ("--ignore-user-config", "--ignore-rules", "--skip-git-repo-check", "--output-schema"):
        assert flag in argv
    assert 'sandbox_mode="read-only"' in argv and 'web_search="disabled"' in argv
    assert 'model_reasoning_summary="detailed"' in argv
    assert 'model_reasoning_effort="high"' in argv and argv[argv.index("-m") + 1] == "gpt-6-astra"
    assert all(f in argv[i + 1] for i, f in ((argv.index("--disable", j), f) for j, f in [(0, "shell_tool")]))
    assert {argv[i + 1] for i, a in enumerate(argv) if a == "--disable"} == set(DISABLED_FEATURES)
    assert list(__import__("pathlib").Path(first["cwd"]).iterdir()) == []  # an empty working directory
    instructions = next(a for a in argv if a.startswith("model_instructions_file="))
    text = json.loads(instructions.split("=", 1)[1])
    assert "How to call your tools" in open(text).read()
    results = json.loads(second["argv"][-1].split("\n", 1)[1])
    assert [r["result"]["ok"] for r in results] == [True, True]


def test_a_turn_in_which_codex_used_its_own_tools_is_discarded(codex):
    make, _ = codex
    acted = reply([("inspect", {"what": "config"})])
    acted.insert(2, {"type": "item.completed", "item": {"id": "c", "type": "command_execution",
                                                        "command": "cat runs/*/metrics.jsonl"}})
    client = make(acted)
    rt, _ = new_runtime()
    agent = LLMAgent(client)
    agent.act(rt.call, 0)
    assert "used one of its own tools (command_execution)" in agent.last_turn["failed"]
    assert agent.tokens_used == 6200  # billed all the same


@pytest.mark.parametrize("events,expect", [
    ([{"type": "turn.failed", "error": {"message": "You've hit your usage limit."}}], "usage limit"),
    ([{"type": "error", "message": "stream disconnected"}], "stream disconnected"),
    ([{"type": "item.completed", "item": {"type": "agent_message", "text": "I will now inspect."}},
      {"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 2}}], "did not follow the reply format"),
    ([], "no reply"),
])
def test_codex_failures_abandon_the_turn(codex, events, expect):
    make, _ = codex
    rt, _ = new_runtime()
    agent = LLMAgent(make(events))
    agent.act(rt.call, 0)
    assert expect in agent.last_turn["failed"], agent.last_turn


def test_codex_preflight_requires_a_sign_in(codex, monkeypatch):
    make, calls = codex
    make().preflight()
    monkeypatch.setenv("FAKE_LOGIN", "Not logged in")
    with pytest.raises(RuntimeError, match="not signed in"):
        make().preflight()
    assert calls() == []  # no model request was made
    with pytest.raises(RuntimeError, match="could not run the Codex CLI"):
        CodexClient(binary="/nonexistent/codex").preflight()


def test_codex_explanations_reasons_and_reasoning_summaries_are_kept(codex):
    make, _ = codex
    client = make(reply([("configure", {"optimizer": {"population": 12}}), ("commit", {})],
                        explanation="Raising the population: reward_std is large next to the trend.",
                        thinking="**Weighing population against batch**"),
                  reply(note="1. Observed ... 5. Path: ..."))
    rt, _ = new_runtime()
    agent = LLMAgent(client)
    agent.act(rt.call, 0)
    first = agent.last_transcript["steps"][0]
    assert first["text"].startswith("Raising the population")
    assert first["reasoning"] == "**Weighing population against batch**"
    assert [c["why"] for c in first["calls"]] == ["because configure", "because commit"]
    assert rt.cfg.population == 12
    schema = __import__("agentzo.agent_codex", fromlist=["reply_schema"]).reply_schema
    shape = schema([{"name": "commit"}])
    assert shape["required"] == ["explanation", "calls", "note"]
    assert shape["properties"]["calls"]["items"]["required"] == ["name", "arguments_json", "why"]
