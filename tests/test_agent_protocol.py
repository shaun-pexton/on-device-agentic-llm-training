"""The agent's prompt as a template filled from the run, its own notes, and its budget of decisions."""
import json
from dataclasses import replace

from agentzo import Runtime, train
from agentzo.agent_llm import NOTES_DOC_CHARS, SYSTEM_PROMPT, LLMAgent, render_prompt
from agentzo.backends.toy import TOY_CONFIG, make_toy

from test_agent import FakeLLM, call, says

CFG = replace(TOY_CONFIG, population=8, train_batch=32)
QUIET = {"log": lambda _: None}


def new_runtime(**kwargs):
    backend, task = make_toy(0)
    return Runtime(backend, task, CFG, meta={"task": "toy", "model": "toy-mlp"}, **kwargs)


def test_the_prompt_is_the_fixed_text_with_the_run_facts_filled_in():
    rt = new_runtime(max_evals=50_000)
    rt.turn_interval = 2560
    run = rt.call("inspect", {"what": "run"})["run"]
    assert run["comparison"] == {"active": ["*"], "population": 8, "sigma": 0.2, "alpha": 0.01, "train_batch": 32,
                                 "evals_per_iteration": 256}
    text = render_prompt(run, task_facts="labels come from a teacher network", decisions=12)
    assert "{" + "goal}" not in text and "{" + "decision_rule}" not in text
    assert "Goal: toy-mlp on toy, judged by accuracy" in text and "Task facts: labels come from a teacher" in text
    assert "every group active, population 8, sigma 0.2, alpha 0.01, 32 problems per member, so 256 evaluations" in text
    assert "Evaluation budget: 50,000 evaluations" in text and "every 2,560 evaluations" in text
    assert "the run has 12" in text
    unlimited = render_prompt(run, goal="Win.")
    assert "Goal: Win." in unlimited and "decision" not in unlimited.split("TURNS, DECISIONS AND BUDGETS")[1][:200]
    # At each turn, the agent decides whether to change the settings.
    for rule in ("one thing at a time", "had its time", "dwell", "Keep the best model", "rarely"):
        assert rule not in SYSTEM_PROMPT


def test_a_decision_is_a_turn_that_commits_and_none_are_left_after_the_budget():
    commit_alpha = lambda a: [says("", call(1, "configure", optimizer={"alpha": a}), call(2, "commit")),
                              says("changed")]
    turns = [commit_alpha(0.02),
             [says("", call(1, "configure", optimizer={"alpha": 0.03}), call(2, "commit"),
                   call(3, "configure", optimizer={"sigma": 0.3}), call(4, "commit")), says("two commits, one turn")],
             [says("kept everything")],  # uses no decision
             commit_alpha(0.05)]
    llm = FakeLLM(turns)
    agent = LLMAgent(llm, val_check=0, decisions=2)
    rt = new_runtime()
    for i in range(4):
        agent.act(rt.call, i)
    assert agent.decisions_used == 2 and rt.cfg.alpha == 0.03 and rt.cfg.sigma == 0.3
    refused = llm.sent[3][1]
    assert all(r.is_error and "No decisions are left" in r.content for r in refused)
    snapshot = json.loads(llm.sent[3][0])
    assert snapshot["decisions"] == {"total": 2, "used": 2, "left": 0}
    again = LLMAgent(FakeLLM([]), decisions=2)
    again.load_state(json.loads(json.dumps(agent.state())))
    assert again.decisions_used == 2


def test_the_agent_keeps_its_own_notes_across_turns_and_a_resume():
    long = "x" * (NOTES_DOC_CHARS + 10)
    llm = FakeLLM([[says("", call(1, "notes", text="alpha 0.02 helped")), says("r1")],
                   [says("r2")],
                   [says("", call(1, "notes", text=long)), says("r3")]])
    agent = LLMAgent(llm, val_check=0)
    rt = new_runtime()
    for i in range(3):
        agent.act(rt.call, i)
    second = json.loads(llm.sent[1][0])
    assert second["your_notes"] == "alpha 0.02 helped" and second["last_rationale"] == "r1"
    result = json.loads(llm.sent[2][1][0].content)
    assert result["truncated_to"] == NOTES_DOC_CHARS and len(agent.notes_doc) == NOTES_DOC_CHARS
    assert rt.agent_calls == 3 * 5  # the notes tool is the harness's own: it never reaches the runtime
    again = LLMAgent(FakeLLM([]))
    again.load_state(json.loads(json.dumps(agent.state())))
    assert again.notes_doc == agent.notes_doc


def test_a_run_wired_through_train_gets_its_interval_and_facts_in_the_prompt(tmp_path):
    seen = []

    class Recorder(FakeLLM):
        def start(self, system, tools):
            seen.append(system)
            return super().start(system, tools)

    rt = new_runtime(run_dir=tmp_path / "run", max_evals=10_000)
    train(rt, 2, LLMAgent(Recorder([[says("r")]]), val_check=0, decisions=5), agent_every=4, **QUIET)
    assert "every 1,024 evaluations" in seen[0] and "the run has 5" in seen[0] and "Evaluation budget: 10,000" in seen[0]


def test_a_reply_that_only_writes_notes_and_closes_ends_the_turn_without_another_request():
    from agentzo.agent_llm import Reply

    closing = Reply(text="saving notes", tool_calls=[call(1, "notes", text="learned: alpha 0.002 moves weights")],
                    closing="1. Observed ... 5. Path ...", input_tokens=1000, output_tokens=100)
    llm = FakeLLM([[closing]])  # one reply only: a second request would fail the test
    agent = LLMAgent(llm, val_check=0)
    agent.act(new_runtime().call, 0)
    assert agent.note == "1. Observed ... 5. Path ..." and agent.notes_doc.startswith("learned")
    assert len(llm.sent[0]) == 1 and agent.last_turn["tokens"] == 1100

    mixed = Reply(text="", tool_calls=[call(1, "notes", text="n"), call(2, "inspect", what="config")],
                  closing="early note", input_tokens=10, output_tokens=1)
    llm = FakeLLM([[mixed, says("final note")]])
    agent = LLMAgent(llm, val_check=0)
    agent.act(new_runtime().call, 0)
    assert agent.note == "final note" and len(llm.sent[0]) == 2  # another call needs its results read first


def test_failed_turns_never_stop_the_run_when_asked(tmp_path):
    from agentzo.agent_llm import AgentTurnError

    down = AgentTurnError("usage limit reached")
    agent = LLMAgent(FakeLLM([[down]] * 6), val_check=0, max_failed_turns=None)
    rt = new_runtime(run_dir=tmp_path / "run")
    train(rt, 6, agent, agent_every=1, **QUIET)
    assert rt.it == 6 and agent.failed_in_a_row == 6 and agent.turns == 0
