"""Optimizer code written by the agent: which problems to score, per-iteration settings, perturbations, shaping, wake."""
import json
from dataclasses import replace

import pytest
import torch

from agentzo import Runtime, train
from agentzo.backends.toy import TOY_CONFIG, make_toy
from agentzo.journal import replay
from agentzo.loop import Scripted
from agentzo.qes import DictStore, QESEngine

QUIET = {"log": lambda _: None}
CFG = replace(TOY_CONFIG, population=8, train_batch=32)
L0, L1 = "layers.0.weight", "layers.1.weight"

GAUSSIAN = """
import torch
def perturb(group, shape, sigma, gen, params):
    return torch.randn(shape, generator=gen, device=gen.device) * sigma
"""

SPARSE = """
import torch
def schedule(ctx):
    return {"noise": {"density": 0.25, "size": 1.5}}
def perturb(group, shape, sigma, gen, params):
    keep = torch.rand(shape, generator=gen, device=gen.device) < params["density"]
    signs = torch.randint(0, 2, shape, generator=gen, device=gen.device) * 2 - 1
    return keep * signs * params["size"]
"""

COMBINED = None  # set below: CURRICULUM's select, schedule and shape with a fixed sparse perturb()

CURRICULUM = """
def select(ctx):
    # problems the perturbed models disagree on first, then unseen ones, 24 in all
    rows = ctx["problems"]
    unseen = [r["i"] for r in rows if r["seen"] == 0]
    split = sorted((r for r in rows if r["seen"]), key=lambda r: -(r["last_reward_sd"] or 0))
    chosen = [r["i"] for r in split][:12] + unseen
    ctx["state"]["calls"] = ctx["state"].get("calls", 0) + 1
    return chosen[:24] if len(chosen) >= 24 else chosen + [r["i"] for r in split[12:]][: 24 - len(chosen)]

def schedule(ctx):
    it = ctx["iteration"]
    return {"sigma": 0.2 if it < 3 else 0.1, "alpha": 0.01 if it < 3 else 0.005, "population": 6}

def shape(diffs, ctx):
    return [1.0 if d > 0 else -1.0 if d < 0 else 0.0 for d in diffs]
"""


COMBINED = CURRICULUM + """
import torch
def perturb(group, shape, sigma, gen, params):
    keep = torch.rand(shape, generator=gen, device=gen.device) < 0.25
    return keep * (torch.randint(0, 2, shape, generator=gen, device=gen.device) * 2 - 1) * 1.5
"""


def runtime(cfg=CFG, **kwargs):
    backend, task = make_toy(0)
    return Runtime(backend, task, cfg, **kwargs), backend


def commit_program(source):
    return [("configure", {"optimizer": {"program": source}}), ("commit", {})]


def test_without_a_program_nothing_changes_and_a_gaussian_program_is_the_default_noise_bit_for_bit():
    plain, b_plain = runtime()
    coded, b_coded = runtime(replace(CFG, program=GAUSSIAN))
    for _ in range(4):
        plain.es_step()
        coded.es_step()
    assert all(torch.equal(b_plain.codes[n], b_coded.codes[n]) for n in b_plain.codes)
    es = [r for r in coded.journal.records if r["k"] == "es"]
    assert es[0]["noise"]["program"] and "noise" not in [r for r in plain.journal.records if r["k"] == "es"][0]


def test_select_schedule_and_shape_steer_each_iteration_and_the_committed_settings_stay(tmp_path):
    rt, _ = runtime(run_dir=tmp_path / "run")
    train(rt, 6, Scripted({0: commit_program(CURRICULUM)}), agent_every=1, **QUIET)
    es = [r for r in rt.journal.records if r["k"] == "es"]
    rows = [json.loads(line) for line in (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()]
    steps = [r for r in rows if r["kind"] == "es"]
    assert [r["sigma"] for r in es] == [0.2, 0.2, 0.2, 0.1, 0.1, 0.1] and [len(r["coeffs"]) for r in es] == [6] * 6
    assert all(len(r["problems"]["i"]) == 24 and r["train_batch"] == 24 for r in steps)
    assert rt.evals["es"] == 6 * 6 * 24  # population 6 from schedule(), 24 problems from select()
    assert all(abs(c) == 1.0 or c == 0.0 for r in es for _, c in r["coeffs"])  # shape() made the coefficients
    assert rt.cfg.population == 8 and rt.cfg.sigma == CFG.sigma  # the committed settings are untouched
    assert rt._program_state == {"calls": 6} and steps[-1]["program"]["state"] == {"calls": 6}
    # the statistics select() read add up: every scored problem was seen by every member of its iterations
    seen = sum(p["seen"] for p in rt.problem_stats)
    assert seen == 6 * 24 and sum(p["members"] for p in rt.problem_stats) == 6 * 24 * 6


def test_a_program_run_replays_and_resumes_exactly(tmp_path):
    script = Scripted({1: commit_program(SPARSE), 4: commit_program(COMBINED)})
    whole, b_whole = runtime(run_dir=tmp_path / "whole", fp_every=1)
    train(whole, 8, script, agent_every=1, **QUIET)
    assert [bool(r.get("noise")) for r in whole.journal.records if r["k"] == "es"] == [False] + [True] * 7

    fresh, _ = make_toy(0)
    result = replay(whole.journal.records, fresh.engine)  # checks each recorded weight checksum
    assert result["iterations"] == 8 and all(torch.equal(fresh.codes[n], b_whole.codes[n]) for n in fresh.codes)

    cut, _ = runtime(run_dir=tmp_path / "cut", fp_every=1)
    train(cut, 6, Scripted({1: commit_program(SPARSE), 4: commit_program(COMBINED)}), agent_every=1, **QUIET)
    cut.close()
    backend, task = make_toy(0)
    again = Runtime(backend, task, run_dir=tmp_path / "cut", resume=True)
    assert again.cfg.program == whole.cfg.program and again._program_state == {"calls": 2}
    cut_view = again.problem_view()  # rebuilt from the metrics
    train(again, 8, None, **QUIET)
    assert all(torch.equal(backend.codes[n], b_whole.codes[n]) for n in backend.codes)
    assert again._program_state == whole._program_state
    assert sum(r["seen"] for r in cut_view) == sum(p["seen"] for p in whole.problem_stats[:]) - 2 * 24
    assert again.problem_view() == whole.problem_view()


def test_a_new_program_is_tried_once_at_configure_and_a_broken_one_is_refused():
    rt, _ = runtime()
    ok = rt.call("configure", {"optimizer": {"program": SPARSE}})
    assert ok["ok"] and ok["program"]["hooks"] == ["perturb", "schedule"]
    assert ok["program"]["perturb"]["ms_per_member"] >= 0 and 0 < ok["program"]["perturb"]["moved_frac"][L0] < 0.5
    assert ok["program"]["next_iteration"]["evaluations"] == 8 * 32
    rt.call("revert")
    for bad, says in [("def select(ctx) return []", "does not load"),
                      ("import os\ndef select(ctx):\n    return [0]", "may import only"),
                      ("def select(ctx):\n    return open('x').read()", "NameError"),
                      ("def select(ctx):\n    return [10**6]", "indices must be distinct"),
                      ("def schedule(ctx):\n    return {'sigma': -1}", "sigma"),
                      ("def schedule(ctx):\n    return {'momentum': 1}", "unknown setting"),
                      ("import torch\ndef perturb(group, shape, sigma, gen, params):\n    return torch.randn(shape)",
                       "not deterministic"),
                      ("import torch\ndef perturb(group, shape, sigma, gen, params):\n    return torch.zeros(3)",
                       "float tensor of shape"),
                      ("x = 1", "defines none of")]:
        result = rt.call("configure", {"optimizer": {"program": bad}})
        assert not result["ok"] and says in result["error"], (bad, result)
    assert rt.cfg.program is None and not rt.has_pending


def test_a_function_that_fails_during_the_run_is_skipped_and_reported(tmp_path):
    flaky = """
import torch
def schedule(ctx):
    if ctx["iteration"] == 2:
        raise RuntimeError("bad day")
    return {"sigma": 0.3}
def perturb(group, shape, sigma, gen, params):
    if group == "layers.1.weight" and params.get("boom"):
        raise ValueError("no noise today")
    return torch.randn(shape, generator=gen, device=gen.device) * sigma
"""
    rt, _ = runtime(run_dir=tmp_path / "run")
    train(rt, 4, Scripted({0: commit_program(flaky)}), agent_every=1, **QUIET)
    es = [r for r in rt.journal.records if r["k"] == "es"]
    assert [r["sigma"] for r in es] == [0.3, 0.3, CFG.sigma, 0.3]  # iteration 2 fell back to the committed sigma
    assert [e["hook"] for e in rt.program_errors] == ["schedule"] and "bad day" in rt.program_errors[0]["error"]
    brief = rt.call("inspect", {"what": "config"})["config"]
    assert brief is not None
    config = rt.call("inspect", {"what": "config"})
    assert config["program"]["errors"][0]["hook"] == "schedule"

    # a perturb() that fails mid-iteration: the iteration is scored again with the plain noise
    boom = flaky.replace('return {"sigma": 0.3}', 'return {"noise": {"boom": True}}')
    rt2, _ = runtime(run_dir=tmp_path / "boom")
    with pytest.raises(ValueError, match="no noise today"):
        rt2._dry_run(replace(rt2.cfg, program=boom))  # a configure would have refused it
    rt2.cfg = replace(rt2.cfg, program=boom)
    record = rt2.es_step()
    assert record["program"]["errors"][0]["hook"] == "perturb" and "noise" not in rt2.journal.records[-1]
    assert rt2.evals["es"] == CFG.population * 32  # it failed before any member was scored


def test_the_program_sees_training_problems_only_and_wake_brings_the_agent_back(tmp_path):
    seen = {}
    rt, _ = runtime(run_dir=tmp_path / "run")
    ctx = rt.program_context()
    seen.update(ctx)
    assert len(ctx["problems"]) == len(rt.task.examples("train")) and "test" not in json.dumps(
        {k: v for k, v in ctx.items() if k not in ("rng", "state")})
    waker = """
def wake(ctx):
    if ctx["recent"] and ctx["recent"][-1]["it"] >= 2:
        return "two iterations done"
"""
    turns = []

    class Agent:
        def act(self, api, it):
            turns.append((it, rt.turn_reason))
            if it == 0:
                for op, args in commit_program(waker):
                    assert api(op, args)["ok"]

    train(rt, 10, Agent(), agent_every=8, **QUIET)  # early turns at most every 2 iterations' worth
    assert turns[0] == (0, "scheduled") and any("program: two iterations done" in r for _, r in turns[1:])


def test_inspect_problems_and_program():
    rt, _ = runtime()
    for op, args in commit_program(CURRICULUM):
        assert rt.call(op, args)["ok"]
    rt.es_step()
    probs = rt.call("inspect", {"what": "problems", "order": "reward_sd", "n": 5})
    assert probs["ok"] and len(probs["problems"]) == 5 and probs["summary"]["scored"] == 24
    prog = rt.call("inspect", {"what": "program"})["program"]
    assert prog["source"] == CURRICULUM and prog["last_step"]["problems"] == 24
    log = rt.call("inspect", {"what": "changes"})["changes"]
    assert log[0]["set"]["program"].startswith("<program ") and "characters>" in log[0]["set"]["program"]


def test_perturb_draws_in_channel_order_on_a_repacked_layout():
    """On the GPU the codes sit in Marlin's order; a program's rows and columns must still mean channels."""

    class Shuffled(DictStore):
        """Codes kept flat in a fixed shuffled order, as a repacking kernel would."""

        def __init__(self, out, inp):
            self.perm = torch.randperm(out * inp, generator=torch.Generator().manual_seed(3))
            super().__init__({"w": torch.full((out * inp // 4, 4), 8, dtype=torch.uint8)})
            self.logical = (out, inp)

        def shape(self, name):
            return list(self.logical)

        def index(self, name, rows, cols):
            return self.perm.view(self.logical)[rows[0]:rows[1], cols[0]:cols[1]]

    store = Shuffled(8, 16)
    engine = QESEngine(store)
    rows_only = """
import torch
def perturb(group, shape, sigma, gen, params):
    out = torch.zeros(shape)
    out[2] = 1.0  # output channel 2 only
    return out + 0 * torch.rand(shape, generator=gen)
"""
    pid = engine.load_program(rows_only)["id"]
    engine.perturb(seed=5, sigma=1.0, active=["w"], noise={"program": pid, "params": {}})
    moved = (store.tensors["w"].reshape(-1).to(torch.int32) != 8)
    expected = torch.zeros(8 * 16, dtype=torch.bool)
    expected[store.perm.view(8, 16)[2]] = True
    assert torch.equal(moved, expected)
    engine.restore()
