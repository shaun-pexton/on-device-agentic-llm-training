"""The LLM agent, the non-LLM controllers, and resuming a run."""
import json
import os
import socket
from dataclasses import replace

import pytest

from agentzo import Runtime, train
from agentzo.agent_llm import SYSTEM_PROMPT, TOOLS, AgentTurnError, LLMAgent, Reply, ToolCall, _group_rows
from agentzo.backends.toy import TOY_CONFIG, make_toy
from agentzo.controllers import BlockBandit, CosineSigma, arms_from, blocks
from agentzo.journal import Journal, replay

CFG = replace(TOY_CONFIG, population=8, train_batch=32)
STEP = 8 * 32  # evaluations of one iteration at these settings
QUIET = {"log": lambda _: None}


def new_runtime(cfg=CFG, **kwargs):
    backend, task = make_toy(0)
    return Runtime(backend, task, cfg, **kwargs), backend


def metrics(path, kind):
    return [r for r in map(json.loads, (path / "metrics.jsonl").read_text().splitlines()) if r["kind"] == kind]


class FakeLLM:
    """Plays back scripted replies, one list per turn, and records what the agent sent."""

    def __init__(self, turns):
        self.turns = list(turns)
        self.sent = []  # per turn: the user snapshot, then each batch of tool results

    def start(self, system, tools):
        assert system.startswith("You are tuning") and "{goal}" not in system and tools is TOOLS
        replies, log = list(self.turns.pop(0)), []
        self.sent.append(log)

        class Conversation:
            def send(self, *, user=None, tool_results=None):
                log.append(user if user is not None else tool_results)
                reply = replies.pop(0)
                if isinstance(reply, Exception):
                    raise reply
                return reply

        return Conversation()


def call(i, name, **arguments):
    arguments.setdefault("why", f"test {name}")
    return ToolCall(f"toolu_{i}", name, arguments)


def says(text, *calls, tokens=(1000, 100)):
    return Reply(text=text, tool_calls=list(calls), input_tokens=tokens[0], output_tokens=tokens[1], model="fake-1")


#### ---- the LLM agent ---- ####


def test_the_agent_sees_where_the_time_goes_and_its_turns_are_timed(tmp_path):
    from agentzo.runtime import step_seconds

    llm = FakeLLM([[says("Kept everything.")]])
    agent = LLMAgent(llm, val_check=0)
    rt, _ = new_runtime(run_dir=tmp_path, max_evals=10**6)
    for _ in range(3):
        rt.es_step()
    agent.act(rt.call, 3)
    snapshot = json.loads(llm.sent[0][0])
    assert all({"score_s", "perturb_s", "update_s"} <= set(r) for r in snapshot["recent"])
    assert snapshot["hours_spent"] == round(sum(map(step_seconds, rt.trajectory)) / 3600, 3)
    assert agent.last_turn["seconds"] >= agent.last_turn["model_seconds"] >= 0
    assert "update_s" in agent.last_system and "hours_spent" in agent.last_system
    assert "on fewer evaluations and in less time" in agent.last_system  # time is part of the goal
    assert step_seconds({"score_s": 1.0, "perturb_s": 0.5, "update_s": 2.0}) == 3.5  # rows without iteration_s
    assert step_seconds({"iteration_s": 9.0, "score_s": 1.0}) == 9.0


def test_agent_turn_runs_tools_commits_and_leaves_itself_a_note(tmp_path):
    llm = FakeLLM([
        [says("Looking first.", call(1, "inspect", what="trajectory", last=5)),
         says("", call(2, "configure", optimizer={"active": ["layers.3.*"], "sigma": 0.1, "alpha": 0.005}),
              call(3, "commit")),
         says("Narrowed to the last layer; expect changed_frac to rise.")],
        [says("", call(4, "configure", optimizer={"sigma": 0.3})),  # never committed
         says("Thinking about a larger sigma.")],
    ])
    agent = LLMAgent(llm, val_check=0)  # no validation check, whose evaluations would change when the turns fall
    rt, _ = new_runtime(run_dir=tmp_path, max_evals=10**6)
    train(rt, 6, agent, agent_every=3, **QUIET)

    assert [r["n_active"] for r in rt.trajectory] == [1] * 6 and rt.cfg.sigma == 0.1  # turn 2's change was discarded
    first, second = (json.loads(turn[0]) for turn in llm.sent)
    assert first["iteration"] == 0 and first["last_rationale"] is None and first["recent"] == []
    assert first["evaluation_budget"] == 10**6 and first["planned_iterations"] == 6 and len(first["groups"]) == 4
    assert second["iteration"] == 3 and "Narrowed to the last layer" in second["last_rationale"]
    assert [r["it"] for r in second["recent"]] == [0, 1, 2] and second["settings"]["active"] == ["layers.3.*"]
    assert second["evaluations_spent"] == 3 * STEP
    # tool results go back as JSON, in order
    assert [json.loads(r.content)["ok"] for r in llm.sent[0][2]] == [True, True]
    assert agent.tokens_used == 3 * 1100 + 2 * 1100 and agent.turns == 2

    turns = metrics(tmp_path, "agent_turn")
    assert [t["it"] for t in turns] == [0, 3] and turns[0]["tool_calls"] == 2 and turns[0]["models"] == ["fake-1"]
    assert turns[0]["cut"] is False and turns[1]["note"] == "Thinking about a larger sigma."
    assert json.loads((tmp_path / "controller.json").read_text())["state"]["turns"] == 2
    audit = [json.loads(line) for line in (tmp_path / "agent_turns.jsonl").read_text().splitlines()]
    assert audit[0]["snapshot"]["iteration"] == 0 and audit[0]["steps"][1]["calls"][0]["name"] == "configure"


def test_out_of_budget_calls_are_refused_but_the_turn_can_still_commit_and_leave_a_note():
    big = (4000, 500)  # 4,500 tokens per request against a 10,000-token turn
    llm = FakeLLM([[
        says("", call(1, "configure", optimizer={"population": 12}), tokens=big),
        says("", call(2, "inspect", what="config"), tokens=big),
        says("Now I'll evaluate, then keep it.", call(3, "evaluate", n=16), call(4, "commit"), tokens=big),  # over
        says("Committed population 12; evaluate was out of budget.", tokens=big),
    ]])
    agent = LLMAgent(llm, turn_tokens=10_000, val_check=0)
    rt, _ = new_runtime()
    agent.act(rt.call, 0)
    assert rt.cfg.population == 12 and not rt.has_pending  # the commit went through
    assert rt.evals["agent"] == 0  # The evaluation request was refused and used no evaluations.
    refused, committed = llm.sent[0][3]
    assert refused.is_error and "budget is used up" in refused.content and json.loads(committed.content)["ok"]
    assert agent.note == "Committed population 12; evaluate was out of budget."
    assert agent.last_turn["cut"] is True and agent.last_turn["tokens"] == 4 * 4500 and len(llm.sent[0]) == 4


def test_a_configure_chosen_in_the_request_that_ran_out_of_budget_still_goes_through():
    # A long read makes the next request cross the budget, before the model can be warned.
    llm = FakeLLM([[
        says("", call(1, "inspect", what="trajectory", last=200), tokens=(3000, 500)),
        says("", call(2, "configure", optimizer={"sigma": 0.05}), call(3, "commit"), tokens=(9000, 500)),  # over
        says("Raised sigma to 0.05.", tokens=(9500, 200)),
    ]])
    agent = LLMAgent(llm, turn_tokens=10_000)
    rt, _ = new_runtime()
    agent.act(rt.call, 0)
    assert rt.cfg.sigma == 0.05 and not rt.has_pending and agent.note == "Raised sigma to 0.05."
    first, second = (json.loads(batch[-1].content) for batch in llm.sent[0][1:3])
    assert first["turn_budget"] == {"tokens_used": 3500, "token_budget": 10_000}
    assert second["turn_budget"]["tokens_used"] == 13_000 and "Your next reply is the last one" in second["notice"]


def test_trajectories_reach_the_model_trimmed_to_the_explained_columns():
    row = {"it": 3, "reward_mean": 0.1234567, "reward_std": 0.0, "score_s": 127.0, "peak_gib": 18.6,
           "over_base_alloc_gib": 0.14, "tokens_es": 0, "train_batch": 16, "evals_es": 2048}
    trimmed = LLMAgent._for_model(ToolCall("c", "inspect", {"what": "trajectory"}), {"ok": True, "trajectory": [row]})
    assert trimmed["trajectory"] == [{"it": 3, "reward_mean": 0.1235, "reward_std": 0.0, "train_batch": 16,
                                      "score_s": 127.0, "evals_es": 2048}]  # timing is explained; memory is not


def test_a_turn_that_ends_without_a_note_says_so_instead_of_keeping_a_stale_one():
    endless = [says("still looking", call(i, "inspect", what="config"), tokens=(4000, 500)) for i in range(9)]
    agent = LLMAgent(FakeLLM([endless]), turn_tokens=10_000)
    agent.note = "I set population 8."
    rt, _ = new_runtime()
    agent.act(rt.call, 5)
    assert agent.note.startswith("I set population 8.") and "left no note: its budget ran out" in agent.note
    assert "still looking" not in agent.note  # text that came with tool calls is not a note


def test_tool_call_limit_applies_within_a_reply_and_warns_before_the_last_request():
    llm = FakeLLM([[says("", *[call(i, "inspect", what="config") for i in range(5)]), says("done")]])
    agent = LLMAgent(llm, max_tool_calls=2, val_check=0)
    rt, _ = new_runtime()
    agent.act(rt.call, 0)
    results = llm.sent[0][1]
    assert [r.is_error for r in results] == [False, False, True, True, True] and rt.agent_calls == 5 + 2  # snapshot reads + calls
    assert agent.last_turn["tool_calls"] == 2 and agent.note == "done"

    llm = FakeLLM([[says("", call(1, "inspect", what="config"), call(2, "inspect", what="config")), says("done")]])
    LLMAgent(llm, max_tool_calls=2).act(new_runtime()[0].call, 0)
    assert "Your next reply is the last one" in json.loads(llm.sent[0][1][-1].content)["notice"]


def test_the_run_token_budget_stops_the_agent_but_not_the_run(tmp_path):
    turn = [says("", call(1, "inspect", what="config"), tokens=(9000, 1000)), says("ok", tokens=(9000, 1000))]
    agent = LLMAgent(FakeLLM([list(turn), list(turn), list(turn)]), total_tokens=40_000)
    rt, _ = new_runtime(run_dir=tmp_path)
    train(rt, 3, agent, agent_every=1, **QUIET)
    assert agent.tokens_used == 40_000 and agent.turns == 2 and rt.it == 3
    assert "skipped" in metrics(tmp_path, "agent_turn")[2]


def test_agent_survives_failed_turns_but_not_a_run_of_them(tmp_path):
    down = AgentTurnError("could not reach the API", tokens=700)
    agent = LLMAgent(FakeLLM([[down], [says("back")], [down], [down], [down]]), max_failed_turns=3)
    rt, _ = new_runtime(run_dir=tmp_path)
    train(rt, 2, agent, agent_every=1, **QUIET)
    assert rt.it == 2 and agent.failed_in_a_row == 0 and agent.turns == 1
    assert agent.tokens_used == 700 + 1100  # the failed request was billed too

    rt2 = Runtime(*make_toy(0), run_dir=tmp_path, resume=True)
    with pytest.raises(AgentTurnError):
        train(rt2, 10, agent, agent_every=1, **QUIET)
    assert rt2.it == 4  # two failed turns were tolerated, the third stopped the run
    assert ["failed" in t for t in metrics(tmp_path, "agent_turn")] == [True, False, True, True, True]


def test_a_refused_state_read_abandons_the_turn_instead_of_crashing(tmp_path):
    from agentzo import MemoryBudget

    backend, task = make_toy(0)
    rt = Runtime(backend, task, replace(CFG, active=("layers.3.*",)),
                 budget=MemoryBudget(limit_bytes=backend.memory()[0] - 1))  # every operation is over budget
    agent = LLMAgent(FakeLLM([]))
    agent.act(rt.call, 0)
    assert "could not read the run's state" in agent.last_turn["failed"]


def test_a_bad_tool_call_is_reported_to_the_model_not_raised():
    llm = FakeLLM([[says("", call(1, "configure", optimizer={"population": 3}), call(2, "launch_missiles")),
                    says("understood")]])
    rt, _ = new_runtime()
    LLMAgent(llm).act(rt.call, 0)
    results = llm.sent[0][1]
    assert [r.is_error for r in results] == [True, True] and "population" in results[0].content


def test_the_model_is_checked_on_validation_before_every_turn_and_compared_problem_by_problem(tmp_path):
    llm = FakeLLM([[says("first")], [says("second")]])
    agent = LLMAgent(llm, val_check=16)
    rt, _ = new_runtime(run_dir=tmp_path)
    agent.act(rt.call, 0)
    train(rt, 1, None, **QUIET)
    agent.act(rt.call, rt.it)

    first, second = (json.loads(turn[0]) for turn in llm.sent)
    assert first["train_problems"] == len(rt.task.examples("train"))
    assert [e["n"] for e in first["validation"]] == [16] and "gained" not in first["validation"][0]
    before, after = second["validation"]
    assert (before["it"], after["it"], after["since_it"], after["compared"]) == (0, 1, 0, 16)
    assert after["gained"] - after["lost"] == round(16 * (after["accuracy"] - before["accuracy"]))
    assert rt.evals["agent"] == 32  # the checks are charged to the agent
    assert Runtime(*make_toy(0), run_dir=tmp_path, resume=True).evaluations == rt.evaluations  # rebuilt on resume

    rt, _ = new_runtime()
    rt._record_evaluation(0, "val", 0.0, "0011")
    paired = rt._record_evaluation(1, "val", 0.0, "0101")
    assert (paired["compared"], paired["gained"], paired["lost"]) == (4, 1, 1)
    assert rt._record_evaluation(2, "val", 0.0, "11")["gained"] == 1  # over the problems both checks scored
    assert "gained" not in rt._record_evaluation(3, "train", 0.0, "1")  # each split is compared with itself

    LLMAgent(FakeLLM([[says("off")]]), val_check=0).act(rt.call, 0)
    assert rt.evals["agent"] == 0
    assert "memorisation" in SYSTEM_PROMPT and "|gained - lost|" in SYSTEM_PROMPT


def test_revert_to_best_returns_weights_and_history_exactly_and_replays(tmp_path):
    rt, backend = new_runtime(run_dir=tmp_path / "run", max_evals=10**6)
    assert rt.call("revert", {"to": "best"})["ok"] is False  # nothing checked yet
    train(rt, 2, None, **QUIET)
    first = rt.call("evaluate", {"split": "val", "n": 32})
    assert first["new_best"] and rt.best["it"] == 2
    at_best = backend.engine("fingerprint"), len(backend._engine.history)
    train(rt, 5, None, **QUIET)
    assert rt.trajectory[-1]["mark_mib"] > 0  # the trained groups were copied before their first change
    rt.call("evaluate", {"split": "val", "n": 16})  # other problems: never a new best, and no vs_best
    assert "vs_best" not in rt.evaluations[-1] and not rt.evaluations[-1]["new_best"] and rt.best["it"] == 2
    assert rt.call("configure", {"optimizer": {"sigma": 0.2, "alpha": 0.01}, "why": "w"})["ok"]

    back = rt.call("revert", {"to": "best", "why": "validation fell"})
    assert back["ok"] and back["to"]["it"] == 2 and back["reverted"]["optimizer"] and back["groups_restored"] == 4
    assert (backend.engine("fingerprint"), len(backend._engine.history)) == at_best and rt.it == 5
    assert rt.cfg.sigma == CFG.sigma  # the uncommitted change went with the revert
    assert rt.call("revert", {"to": "latest"})["ok"] is False
    assert rt._solved["val"][0] == 2  # the next check is compared with the best's problems
    train(rt, 9, None, **QUIET)  # training goes on from the best, with fresh noise
    rt.finish()

    records = Journal.load(tmp_path / "run" / "journal.jsonl")
    assert [r["k"] for r in records if r["k"] in ("mark", "back")] == ["mark", "back"]
    assert next(r for r in records if r["k"] == "back")["why"] == "validation fell"
    fresh, _ = make_toy(0)
    assert replay(records, fresh.engine)["iterations"] == 9  # includes the weight checksum after the revert
    assert fresh.engine("fingerprint") == backend.engine("fingerprint")


def test_a_resumed_run_keeps_its_best_and_can_still_return_to_it(tmp_path):
    rt, backend = new_runtime(run_dir=tmp_path, max_evals=10**6)
    train(rt, 2, None, **QUIET)
    rt.call("evaluate", {"split": "val", "n": 32})
    at_best = backend.engine("fingerprint")
    train(rt, 4, None, **QUIET)
    rt.close()

    resumed = Runtime(*make_toy(0), run_dir=tmp_path, resume=True)
    assert resumed.best == rt.best and resumed.evaluations[-1]["new_best"]
    assert resumed.call("revert", {"to": "best"})["ok"]
    assert resumed.backend.engine("fingerprint") == at_best


def test_a_new_best_needs_a_higher_score_on_the_same_problems_and_no_pending_edits():
    rt, backend = new_runtime()
    marks = []
    backend._engine.mark = lambda: marks.append(rt.it) or {"mark_bytes": 0}
    for n, acc, edits, expected in [(4, 0.25, [], True), (4, 0.25, [], False), (8, 0.9, [], False),
                                    (4, 0.5, [{"group": "g"}], False), (4, 0.5, [], True)]:
        rt._pending_edits = edits
        record = {"n": n, "accuracy": acc}
        rt._maybe_mark(record, "1" * int(acc * n) + "0" * (n - int(acc * n)))
        assert record["new_best"] is expected
    assert len(marks) == 2 and rt.best["accuracy"] == 0.5 and record["vs_best"]["gained"] == 1


def test_large_models_are_summarised_by_block_in_the_snapshot():
    groups = [{"name": f"model.layers.{b}.{part}", "n_params": 100 * (1 + (part == "mlp")), "saturated_frac": 0.1 * b,
               "updates": b, "changed": 5, "scale_spread": 2.0 + b, "code_hist": [0] * 16}
              for b in range(12) for part in ("attn.qkv_proj", "mlp")]
    rows = _group_rows(groups)
    assert len(rows) == 12 and rows[10] == {
        "block": "block 10", "pattern": "model.layers.10.*", "groups": 2, "n_params": 300, "saturated_frac": 1.0,
        "updates": 10, "changed": 10, "scale_spread": 12.0}
    assert len(json.dumps(rows)) < len(json.dumps(groups)) / 2
    assert _group_rows(groups[:4])[0] == {"name": "model.layers.0.attn.qkv_proj", "n_params": 100,
                                          "saturated_frac": 0.0, "updates": 0, "changed": 5, "scale_spread": 2.0}


def test_the_system_prompt_states_the_runtime_limits_it_relies_on():
    from agentzo import runtime

    assert "may not exceed 1" in SYSTEM_PROMPT and runtime.MAX_ALPHA_OVER_SIGMA == 1.0
    assert "Even, 4 to 512" in json.dumps(TOOLS) and runtime.POPULATION_RANGE == (4, 512)
    assert "within the last 50" in SYSTEM_PROMPT and runtime.ESConfig().window == 50
    assert [t["name"] for t in TOOLS if t["name"] != "notes"] == list(runtime.OPS)  # notes is the harness's own


#### ---- Claude through the real SDK, with the network stubbed out ---- ####


def _claude(handler, model="claude-fable-5-2", api_key="test-key", **kwargs):
    anthropic = pytest.importorskip("anthropic")
    import httpx2

    from agentzo.agent_anthropic import AnthropicClient

    seen = []

    def transport(request):
        seen.append(request)
        reply = handler(len(seen), json.loads(request.content) if request.content else None)
        if isinstance(reply, Exception):
            raise reply
        status, payload = reply
        return httpx2.Response(status, json=payload) if isinstance(payload, dict) else httpx2.Response(status, text=payload)

    sdk = anthropic.Anthropic(api_key=api_key, max_retries=0,
                              http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(transport)))
    return AnthropicClient(model, client=sdk, **kwargs), seen


def _message(content, stop_reason="end_turn", model="claude-fable-5-2", usage=(1200, 80), **extra):
    return {"id": "msg_01", "type": "message", "role": "assistant", "model": model, "content": content,
            "stop_reason": stop_reason, "stop_sequence": None,
            "usage": {"input_tokens": usage[0], "output_tokens": usage[1]}, **extra}


def test_claude_requests_have_the_right_shape_and_echo_thinking_blocks():
    def handler(n, body):
        if n == 1:
            return 200, _message([{"type": "thinking", "thinking": "", "signature": "sig-abc"},
                                  {"type": "text", "text": "Checking. "},
                                  {"type": "tool_use", "id": "toolu_01", "name": "configure",
                                   "input": {"optimizer": {"population": 3}, "why": "w"}},
                                  {"type": "tool_use", "id": "toolu_02", "name": "configure",
                                   "input": {"optimizer": {"population": 12}, "why": "w"}},
                                  {"type": "tool_use", "id": "toolu_03", "name": "commit", "input": {}}],
                                 stop_reason="tool_use")
        return 200, _message([{"type": "text", "text": "Raised the population to 12."}])

    client, seen = _claude(handler, effort="medium")
    rt, _ = new_runtime()
    agent = LLMAgent(client)
    agent.act(rt.call, 0)
    assert rt.cfg.population == 12 and not rt.has_pending
    assert agent.note == "Raised the population to 12." and agent.tokens_used == 2 * 1280
    assert agent.last_turn["models"] == ["claude-fable-5-2"]
    usage = agent.last_turn["usage"]
    assert usage["requests"] == 2 and usage["input"] + usage["output"] == 2 * 1280
    assert usage["bytes_up"] > 0 and usage["bytes_down"] > 0

    first, second = (json.loads(r.content) for r in seen)
    assert seen[0].url.path == "/v1/messages" and "server-side-fallback-2026-07-01" in seen[0].headers["anthropic-beta"]
    assert first["model"] == "claude-fable-5-2" and first["max_tokens"] == 16000 and first["fallbacks"] == "default"
    assert first["system"] == agent.last_system and [t["name"] for t in first["tools"]] == \
        ["inspect", "configure", "evaluate", "notes", "commit", "revert"]
    assert first["output_config"] == {"effort": "medium"}
    assert first["cache_control"] == {"type": "ephemeral"}  # the turn's later requests read the conversation from cache
    assert not {"thinking", "temperature", "tool_choice"} & set(first)  # all three are rejected or pointless here
    assert [m["role"] for m in first["messages"]] == ["user"]

    assert [m["role"] for m in second["messages"]] == ["user", "assistant", "user"]
    echoed = second["messages"][1]["content"]
    assert echoed[0]["type"] == "thinking" and echoed[0]["signature"] == "sig-abc"
    assert [b["id"] for b in echoed if b["type"] == "tool_use"] == ["toolu_01", "toolu_02", "toolu_03"]
    results = second["messages"][2]["content"]  # every result in one user message, in order
    assert [(r["type"], r["tool_use_id"]) for r in results] == \
        [("tool_result", "toolu_01"), ("tool_result", "toolu_02"), ("tool_result", "toolu_03")]
    assert [r.get("is_error", False) for r in results] == [True, False, False]  # the failed call is flagged as such
    assert json.loads(results[2]["content"])["committed"] == {"optimizer": True, "edits": 0}


def test_claude_failures_become_abandoned_turns_and_are_still_billed():
    import httpx2

    refusal = _message([], stop_reason="refusal", usage=(900, 0),
                       stop_details={"type": "refusal", "category": "cyber", "explanation": "declined"})
    error = {"type": "error", "error": {"type": "x", "message": "nope"}}
    for reply, expect, tokens in [
        ((200, refusal), "declined the request (category: cyber)", 900),
        ((200, _message([{"type": "text", "text": "cut"}], stop_reason="max_tokens", usage=(12000, 16000))),
         "cut off at max_tokens", 28000),
        ((429, error), "rate limited", 0),
        ((529, error), "API error 529", 0),
        ((400, error), "API error 400", 0),
        (httpx2.ConnectError("no route to host"), "could not reach the API", 0),
        ((200, "<html>Please sign in to the hotel wifi</html>"), "not a message", 0),
        ((200, {"hello": "world"}), "not a message", 0),
    ]:
        client, _ = _claude(lambda n, body: reply)
        rt, _ = new_runtime()
        agent = LLMAgent(client)
        agent.act(rt.call, 0)
        assert expect in agent.last_turn["failed"], (reply, agent.last_turn)
        assert agent.tokens_used == tokens and agent.last_turn["tokens"] == tokens


def test_missing_credentials_fail_the_preflight_before_anything_is_loaded(monkeypatch):
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", "/nonexistent")  # no stored login either
    client, seen = _claude(lambda n, body: (200, {}), api_key=None)
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        client.preflight()
    assert not seen  # nothing was sent
    agent = LLMAgent(client)  # and without the preflight, a turn is abandoned rather than crashing the run
    agent.act(new_runtime()[0].call, 0)
    assert "failed" in agent.last_turn

    model = {"id": "claude-fable-5-2", "type": "model", "display_name": "Claude Fable 5.2",
             "created_at": "2026-10-01T00:00:00Z"}
    ok, seen = _claude(lambda n, body: (200, model))
    ok.preflight()
    assert seen[0].method == "GET" and seen[0].url.path == "/v1/models/claude-fable-5-2"
    error = {"type": "error", "error": {"type": "x", "message": "nope"}}
    for status, expect in [(401, "rejected the credentials"), (404, "does not know the model")]:
        with pytest.raises(RuntimeError, match=expect):
            _claude(lambda n, body: (status, error))[0].preflight()


def test_models_without_server_side_fallback_use_the_plain_endpoint():
    client, seen = _claude(lambda n, body: (200, _message([{"type": "text", "text": "ok"}], model="claude-haiku-5-5")),
                           model="claude-haiku-5-5")
    rt, _ = new_runtime()
    LLMAgent(client).act(rt.call, 0)
    body = json.loads(seen[0].content)
    assert "fallbacks" not in body and "anthropic-beta" not in seen[0].headers and "output_config" not in body


#### ---- controllers without an LLM ---- ####


def test_blocks_and_arms():
    names = ["model.layers.0.attn.qkv_proj", "model.layers.0.mlp.down_proj", "model.layers.11.attn.qkv_proj", "lm_head"]
    assert blocks(names) == {"block 0": names[:2], "block 11": names[2:3], "other": names[3:]}
    deep = [f"model.layers.{b}.{part}" for b in range(28) for part in ("attn", "mlp")]
    arms = arms_from(deep, 4)
    assert list(arms) == ["block 0 to 6", "block 7 to 13", "block 14 to 20", "block 21 to 27"]
    assert all(len(members) == 14 for members in arms.values()) and sum(arms.values(), []) == deep
    assert arms_from(names, 4) == blocks(names)  # no more blocks than arms: one arm each


@pytest.mark.parametrize("budgeted", [False, True], ids=["by iterations", "by evaluations"])
def test_cosine_sigma_decays_sigma_and_keeps_the_ratio(budgeted):
    rt, _ = new_runtime(max_evals=20 * STEP if budgeted else None)
    train(rt, 20, CosineSigma(), agent_every=5, **QUIET)
    sigmas = [r["sigma"] for r in rt.trajectory][::5]
    assert sigmas[0] == pytest.approx(0.2) and sigmas[1] == pytest.approx(0.2 * (0.1 + 0.9 * 0.5 * (1 + 2**-0.5)))
    assert sigmas == sorted(sigmas, reverse=True) and sigmas[-1] < 0.05
    assert all(r["alpha"] / r["sigma"] == pytest.approx(0.05) for r in rt.trajectory)


class FakeRun:
    """Just enough of the five operations to drive a controller with a made-up reward history."""

    def __init__(self, names):
        self.names, self.trajectory, self.active, self.requests = names, [], None, []

    def __call__(self, op, args):
        self.requests.append(op)
        if op == "inspect":
            return {"ok": True, "groups": [{"name": n} for n in self.names], "trajectory": self.trajectory}
        if op == "configure":
            self.active = args["optimizer"]["active"]
        return {"ok": True}

    def play(self, start, rewards):
        self.trajectory += [{"it": start + i, "reward_mean": r} for i, r in enumerate(rewards)]


def test_block_bandit_credits_the_arm_that_was_active_and_prefers_the_better_one():
    run = FakeRun(["layers.0.w", "layers.1.w"])
    bandit = BlockBandit(exploration=0.1)
    bandit.act(run, 0)
    assert run.active == ["layers.0.w"]
    run.play(0, [5.0, 5.0, 4.0, 4.0])  # reward fell while block 0 was trained
    bandit.act(run, 4)
    assert run.active == ["layers.1.w"] and bandit.credit == {"block 0": -1.0}
    run.play(4, [4.0, 4.0, 6.0, 6.0])  # and rose while block 1 was
    bandit.act(run, 8)
    assert run.active == ["layers.1.w"] and bandit.credit == {"block 0": -1.0, "block 1": 2.0}
    assert bandit.last_turn == {"controller": "bandit", "chose": "block 1", "credited": "block 1", "gain": 2.0}

    run.play(8, [6.0])  # a turn too short to judge: keep going, credit nothing, change nothing
    before = len(run.requests)
    bandit.act(run, 9)
    assert "kept" in bandit.last_turn and bandit.pulls == {"block 0": 1, "block 1": 1}
    assert "configure" not in run.requests[before:]


def test_block_bandit_tries_every_block_then_keeps_choosing(tmp_path):
    bandit = BlockBandit()
    rt, _ = new_runtime(run_dir=tmp_path)
    train(rt, 28, bandit, agent_every=4, **QUIET)
    assert all(r["n_active"] == 1 for r in rt.trajectory)
    chosen = [t["chose"] for t in metrics(tmp_path, "agent_turn")]
    assert chosen[:4] == ["block 0", "block 1", "block 2", "block 3"] and len(chosen) == 7
    assert sum(bandit.pulls.values()) == 6 and set(bandit.pulls) == set(bandit.arms)  # the 7th choice is uncredited


def test_turns_and_reports_are_spaced_by_evaluations_so_cheaper_iterations_do_not_buy_more(tmp_path):
    class Cheapen:
        """Count every turn; on the first, cut evaluations per iteration to a quarter (population 8 to 4, batch 32 to 16)."""

        turns = 0

        def act(self, api, iteration):
            self.turns += 1
            if self.turns == 1:
                assert api("configure", {"optimizer": {"population": 4, "train_batch": 16}})["ok"]
                assert api("commit", {})["ok"]

    budget = 12 * STEP
    plain, _ = new_runtime(run_dir=tmp_path / "plain", max_evals=budget)
    train(plain, 1000, None, report_every=3, report_split="test", report_n=64, **QUIET)
    counter = Cheapen()
    cheap, _ = new_runtime(run_dir=tmp_path / "cheap", max_evals=budget)
    train(cheap, 1000, counter, agent_every=3, report_every=3, report_split="test", report_n=64, **QUIET)
    assert cheap.it == 12 * 4 and cheap.spent() == budget  # four times the iterations for the same evaluations
    assert counter.turns == 4  # one per three baseline iterations' worth, exactly as an arm that changed nothing
    assert len(metrics(tmp_path / "cheap", "report")) == len(metrics(tmp_path / "plain", "report")) == 4


def test_the_evaluation_budget_is_never_exceeded(tmp_path):
    class Evaluator:
        def __init__(self):
            self.answers = []

        def act(self, api, iteration):
            self.answers.append(api("evaluate", {"split": "val", "n": 100}))

    agent = Evaluator()
    rt, _ = new_runtime(replace(CFG, train_batch=8), run_dir=tmp_path, max_evals=248)  # a step costs 64
    train(rt, 50, agent, agent_every=1, **QUIET)
    # turn: evaluate 100 -> 100.  step -> 164.  turn: only 84 left, refused.  step -> 228.  a third step would not fit.
    assert [a["ok"] for a in agent.answers] == [True, False] and "84 are left" in agent.answers[1]["error"]
    assert (rt.evals["agent"], rt.it, rt.spent()) == (100, 2, 228)
    assert Journal.load(tmp_path / "journal.jsonl")[0]["max_evals"] == 248


#### ---- resuming ---- ####


def es_records(path):
    return [r for r in Journal.load(path / "journal.jsonl") if r["k"] == "es"]


def crash_at(rt, iteration):
    step = rt.es_step

    def dies():
        if rt.it == iteration:
            raise KeyboardInterrupt
        return step()

    rt.es_step = dies


class Sloppy:
    """Makes one invalid request per turn, so the error counter has something to restore."""

    def act(self, api, iteration):
        assert api("configure", {"optimizer": {"population": 3}})["ok"] is False


@pytest.mark.parametrize("make_controller", [lambda: None, BlockBandit, CosineSigma, Sloppy],
                         ids=["plain", "bandit", "cosine", "sloppy"])
def test_a_resumed_run_is_identical_to_an_uninterrupted_one(tmp_path, make_controller):
    whole, backend = new_runtime(run_dir=tmp_path / "whole", seed=4)
    train(whole, 12, make_controller(), agent_every=3, **QUIET)

    first, _ = new_runtime(run_dir=tmp_path / "cut", seed=4)
    crash_at(first, 7)
    with pytest.raises(KeyboardInterrupt):
        train(first, 12, make_controller(), agent_every=3, **QUIET)
    journal = tmp_path / "cut" / "journal.jsonl"
    journal.write_text(journal.read_text() + '{"k": "es", "it": 7, "coe')  # and a line cut off mid-write

    fresh_backend, task = make_toy(0)
    resumed = Runtime(fresh_backend, task, run_dir=tmp_path / "cut", resume=True)  # seed and settings come from the run
    assert resumed.it == 7 and resumed.seed == 4 and resumed.evals["es"] == first.evals["es"]
    assert (resumed.agent_calls, resumed.agent_errors) == (first.agent_calls, first.agent_errors)
    assert len(resumed.trajectory) == 7
    train(resumed, 12, make_controller(), agent_every=3, **QUIET)

    assert fresh_backend.engine("fingerprint") == backend.engine("fingerprint")
    assert es_records(tmp_path / "cut") == es_records(tmp_path / "whole")
    assert resumed.evals == whole.evals
    assert (resumed.agent_calls, resumed.agent_errors) == (whole.agent_calls, whole.agent_errors)
    assert replay(Journal.load(journal), make_toy(0)[0].engine)["iterations"] == 12


def test_a_crash_between_the_agent_turn_and_the_step_does_not_repeat_the_turn(tmp_path):
    whole, backend = new_runtime(run_dir=tmp_path / "whole")
    train(whole, 12, BlockBandit(), agent_every=3, **QUIET)

    first, _ = new_runtime(run_dir=tmp_path / "cut")
    crash_at(first, 6)  # the agent has just acted before iteration 6; the step never runs
    with pytest.raises(KeyboardInterrupt):
        train(first, 12, BlockBandit(), agent_every=3, **QUIET)
    assert json.loads((tmp_path / "cut" / "controller.json").read_text())["next_turn"] == 9 * STEP

    fresh_backend, task = make_toy(0)
    resumed = Runtime(fresh_backend, task, run_dir=tmp_path / "cut", resume=True)
    train(resumed, 12, BlockBandit(), agent_every=3, **QUIET)
    assert fresh_backend.engine("fingerprint") == backend.engine("fingerprint")
    assert resumed.agent_calls == whole.agent_calls and es_records(tmp_path / "cut") == es_records(tmp_path / "whole")


def test_resume_repairs_a_metrics_line_cut_off_by_a_crash(tmp_path):
    rt, _ = new_runtime(run_dir=tmp_path)
    for _ in range(3):
        rt.es_step()
    metrics = tmp_path / "metrics.jsonl"
    metrics.write_text(metrics.read_text() + '{"kind": "es", "it": 3, "rew')  # died mid-write
    resumed = Runtime(*make_toy(0), run_dir=tmp_path, resume=True)
    resumed.es_step()
    rows = [json.loads(line) for line in metrics.read_text().splitlines()]  # every line is whole again
    assert [r["it"] for r in rows if r["kind"] == "es"] == [0, 1, 2, 3]


def test_resume_takes_the_optimizer_counters_from_the_journal(tmp_path):
    rt, _ = new_runtime(run_dir=tmp_path)
    for _ in range(5):
        rt.es_step()
    lines = (tmp_path / "metrics.jsonl").read_text().splitlines()
    (tmp_path / "metrics.jsonl").write_text("\n".join(lines[:-1]) + "\n")  # died after the journal, before the metrics
    resumed = Runtime(*make_toy(0), run_dir=tmp_path, resume=True)
    assert resumed.it == 5 and resumed.evals["es"] == 5 * STEP


def test_resume_refuses_a_different_base_model_and_a_run_that_is_still_running(tmp_path):
    rt, _ = new_runtime(run_dir=tmp_path)
    train(rt, 2, **QUIET)
    with pytest.raises(RuntimeError, match="base model"):
        Runtime(*make_toy(1), run_dir=tmp_path, resume=True)

    lock = tmp_path / "run.lock"
    assert not lock.exists()  # a finished run holds no lock
    here = socket.gethostname()
    for holder, refused in [({"pid": os.getppid(), "host": here}, True),          # another live process
                            ({"pid": 2**22 + 4321, "host": here}, False),          # a process that is gone
                            ({"pid": 1, "host": "some-other-node"}, True)]:       # cannot tell: assume it is running
        lock.write_text(json.dumps(holder))
        if refused:
            with pytest.raises(FileExistsError, match="in use"):
                Runtime(*make_toy(0), run_dir=tmp_path, resume=True)
            assert json.loads(lock.read_text()) == holder  # and the other process's lock is left alone
        else:
            Runtime(*make_toy(0), run_dir=tmp_path, resume=True).close()
            assert not lock.exists()


#### ---- wake conditions and the agent's memory ---- ####


class Recorder:
    """Sets the given wake conditions at its first turn and records when and why it was consulted."""

    def __init__(self, wake):
        self.wake, self.turns = wake, []

    def act(self, api, iteration):
        if not self.turns:
            assert api("configure", {"optimizer": {"wake": self.wake}})["ok"] and api("commit", {})["ok"]
        self.turns.append((iteration, api("inspect", {"what": "config"})["turn_reason"]))


def test_a_wake_condition_brings_the_agent_back_early_but_at_most_every_quarter_interval():
    rt, _ = new_runtime()
    agent = Recorder([{"metric": "reward_std", "at_least": 0.0, "for": 2}])  # always true once 2 iterations ran
    train(rt, 12, agent, agent_every=8, **QUIET)
    assert [it for it, _ in agent.turns] == [0, 2, 4, 6, 8, 10]
    reasons = dict(agent.turns)
    assert reasons[0] == reasons[8] == "scheduled" and reasons[2].startswith("woken early: reward_std >= 0")


def test_a_wake_condition_that_does_not_hold_leaves_the_schedule_alone():
    rt, _ = new_runtime()
    agent = Recorder([{"metric": "changed_frac", "at_least": 2.0, "for": 1}])  # a fraction never reaches 2
    train(rt, 12, agent, agent_every=4, **QUIET)
    assert [it for it, _ in agent.turns] == [0, 4, 8]


def test_wake_conditions_and_the_wake_schedule_survive_a_resume(tmp_path):
    rt, _ = new_runtime(run_dir=tmp_path / "run")
    train(rt, 3, Recorder([{"metric": "reward_std", "at_least": 0.0, "for": 2}]), agent_every=8, **QUIET)
    resumed = Runtime(make_toy(0)[0], make_toy(0)[1], run_dir=tmp_path / "run", resume=True)
    assert resumed.cfg.wake == ({"metric": "reward_std", "at_least": 0.0, "for": 2},)
    later = Recorder([])
    later.turns = [(-1, "set")]  # do not configure again
    train(resumed, 6, later, agent_every=8, **QUIET)
    assert [it for it, _ in later.turns[1:]] == [4]  # last turn at 2, so woken again two iterations later


@pytest.mark.parametrize("wake,error", [
    ([{"metric": "loss", "at_most": 1, "for": 2}], "metric must be one of"),
    ([{"metric": "reward_std", "for": 2}], "exactly one of"),
    ([{"metric": "reward_std", "at_most": 0, "at_least": 1, "for": 2}], "exactly one of"),
    ([{"metric": "reward_std", "at_most": 0, "for": 500}], "between"),
    ([{"metric": "reward_std", "at_most": 0, "for": 2, "when": 1}], "unknown argument"),
    ([{"metric": "reward_std", "at_most": 0, "for": 1}] * 5, "at most 4"),
])
def test_bad_wake_conditions_are_refused(wake, error):
    rt, _ = new_runtime()
    result = rt.call("configure", {"optimizer": {"wake": wake}})
    assert not result["ok"] and error in result["error"], result


def test_the_agent_gets_its_last_rationale_and_why_it_was_called():
    turns = [[says(f"note {i}")] for i in range(5)]
    llm = FakeLLM(turns)
    agent = LLMAgent(llm)
    rt, _ = new_runtime()
    for i in range(5):
        agent.act(rt.call, i)
    snapshot = json.loads(llm.sent[4][0])
    assert snapshot["last_rationale"] == "note 3" and snapshot["your_notes"] is None
    assert snapshot["turn_reason"] == "scheduled"
    again = LLMAgent(FakeLLM([]))
    again.load_state(json.loads(json.dumps(agent.state())))
    assert [n["note"] for n in again.notes] == ["note 2", "note 3", "note 4"]
    old = LLMAgent(FakeLLM([]))
    old.load_state({"note": "from an older run", "tokens_used": 0, "turns": 1})  # a state without `notes`
    assert old.notes == [{"iteration": None, "note": "from an older run"}]


#### ---- explanations: a reason with every call ---- ####


def test_a_configure_without_a_why_is_refused_and_one_with_a_why_is_journaled(tmp_path):
    llm = FakeLLM([[
        says("Trying to change sigma without saying why.",
             ToolCall("toolu_1", "configure", {"optimizer": {"sigma": 0.1, "alpha": 0.005}})),
        says("Now with a reason.",
             call(2, "configure", optimizer={"sigma": 0.1, "alpha": 0.005}, why="Larger steps: reward_std is high."),
             call(3, "configure", edit={"group": "layers.3.weight", "rows": [0, 1], "cols": [0, 2], "delta": 1},
                  why="Channel 0 looks clipped; shifting it up should fix the format errors."),
             call(4, "commit", why="Keep both.")),
        says("1. Observed ... 5. Path: read the trajectory, then raised sigma."),
    ]])
    rt, _ = new_runtime(run_dir=tmp_path)
    agent = LLMAgent(llm)
    agent.act(rt.call, 0)
    refused = json.loads(llm.sent[0][1][0].content)
    assert not refused["ok"] and "needs a `why`" in refused["error"]
    assert rt.cfg.sigma == 0.1  # the second request went through

    steps = agent.last_transcript["steps"]
    assert steps[0]["calls"][0]["why"] is None and not steps[0]["calls"][0]["ok"]
    assert [c["why"] for c in steps[1]["calls"]] == ["Larger steps: reward_std is high.",
                                                       "Channel 0 looks clipped; shifting it up should fix the "
                                                       "format errors.", "Keep both."]
    assert steps[1]["text"] == "Now with a reason." and "why" not in steps[1]["calls"][0]["arguments"]

    records = Journal.load(tmp_path / "journal.jsonl")
    config = next(r for r in records if r["k"] == "config")
    edit = next(r for r in records if r["k"] == "edit")
    assert config["why"] == ["Larger steps: reward_std is high."]
    assert edit["why"].startswith("Channel 0 looks clipped")
    rows = metrics(tmp_path, "agent")
    assert [r.get("why") for r in rows][-3:] == [c["why"] for c in steps[1]["calls"]]
    assert all("why" not in r["args"] for r in rows)


def test_why_is_optional_for_other_controllers_and_a_reverted_reason_is_not_journaled(tmp_path):
    rt, _ = new_runtime(run_dir=tmp_path)
    assert rt.call("configure", {"optimizer": {"population": 12}})["ok"]  # the bandit and cosine arms give none
    assert rt.call("commit")["ok"]
    assert rt.call("configure", {"optimizer": {"population": 16}, "why": "dropped"})["ok"]
    assert rt.call("revert")["ok"]
    assert rt.call("configure", {"optimizer": {"population": 20}, "why": 3}) == {"ok": False,
                                                                               "error": "`why` must be a string"}
    configs = [r for r in Journal.load(tmp_path / "journal.jsonl") if r["k"] == "config"]
    assert len(configs) == 1 and "why" not in configs[0] and rt.cfg.population == 12


def test_the_prompt_asks_for_explanations_and_every_tool_requires_a_why():
    assert "first explain in plain English" in SYSTEM_PROMPT and "5. Path" in SYSTEM_PROMPT
    assert all("why" in t["input_schema"]["required"] for t in TOOLS if t["name"] != "notes")
