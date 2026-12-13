"""Render the poster figures from run directories produced by the toy backend."""
from dataclasses import replace

import pytest

from agentzo import Runtime, train
from agentzo.backends.toy import TOY_CONFIG, make_toy
from agentzo.loop import Scripted

QUIET = {"log": lambda _: None}


def test_every_figure_renders_from_toy_runs(tmp_path, capsys):
    pytest.importorskip("matplotlib")
    from agentzo import figures

    cfg = replace(TOY_CONFIG, population=8, train_batch=32)
    for name, script in (("plain", None),
                         ("agent", Scripted({2: [("configure", {"optimizer": {"alpha": 0.02}, "why": "test"}),
                                                 ("commit", {})]}))):
        backend, task = make_toy(0)
        rt = Runtime(backend, task, cfg, run_dir=tmp_path / name,
                     meta={"agent": "llm" if script else "none", "model": "toy"})
        train(rt, 6, script, agent_every=1 if script else 10, report_every=2, report_split="test", **QUIET)
        if script:  # validation checks, as the LLM agent makes at every turn
            rt.call("evaluate", {"split": "val", "n": 32})
            rt.es_step()
            rt.call("evaluate", {"split": "val", "n": 32})
        rt.finish()
    figures.main([str(tmp_path / "plain"), str(tmp_path / "agent"), "--out", str(tmp_path / "figs"),
                  "--target", "0.1"])
    made = {p.name for p in (tmp_path / "figs").iterdir()}
    assert {"accuracy_vs_evals.png", "accuracy_vs_tokens.png", "evals_to_target.png", "memory.png",
            "timeline_agent.png", "accuracy_vs_hours.png", "time_split.png", "hours_to_target.png"} <= made


def test_hours_count_steps_and_agent_turns_but_not_test_reports():
    from agentzo.figures import hours_at, time_parts

    lines = [{"kind": "report", "split": "test", "evals_es": 0, "evals_agent": 0, "accuracy": 0.03},
             {"kind": "es", "iteration_s": 3600.0, "score_s": 2000.0, "update_s": 1500.0, "perturb_s": 100.0},
             {"kind": "agent_turn", "seconds": 1800.0},
             {"kind": "es", "score_s": 1000.0, "update_s": 800.0, "perturb_s": 0.0},  # a row without iteration_s
             {"kind": "report", "split": "test", "evals_es": 20, "evals_agent": 2, "accuracy": 0.1}]
    assert hours_at(lines) == [(0, 0.0, 0.03), (22, 2.0, 0.1)]
    parts = time_parts(lines)
    assert parts["score_s"] == 3000 / 3600 and parts["agent_s"] == 0.5
