"""The simulated phone end to end, on the toy model."""
from dataclasses import replace

import pytest
import torch

from agentzo import ESConfig, MemoryBudget, MemoryBudgetExceeded, Runtime, Scripted, train
from agentzo import codes as C
from agentzo.backends.toy import TOY_CONFIG, ToyBackend, make_toy
from agentzo.journal import Journal, ReplayMismatch, replay
from agentzo.qes import DictStore, EngineBroken, QESEngine

CFG = replace(TOY_CONFIG, population=8)
QUIET = {"log": lambda _: None}


def new_runtime(cfg=CFG, toy_seed=0, **kwargs):
    backend, task = make_toy(toy_seed)
    return Runtime(backend, task, cfg, **kwargs), backend


def fingerprint(backend):
    return backend.engine("fingerprint")


def noise_coeffs(k: int, pairs: int = 8):
    gen = torch.Generator().manual_seed(1000 + k)
    out = []
    for s, c in zip(torch.randint(1, 2**30, (pairs,), generator=gen).tolist(),
                    torch.randn(pairs, generator=gen).tolist()):
        out += [(s, c), (-s, -c)]
    return out


def mid_codes(*names, shape=(120, 120)):
    return {n: torch.full(shape, 8, dtype=torch.uint8) for n in names}


#### ---- optimizer ---- ####


def test_mirror_seeds_are_exact_negatives():
    plus = C.stochastic_perturbation((50, 50), "cpu", 31, 0.9, 4)
    minus = C.stochastic_perturbation((50, 50), "cpu", -31, 0.9, 4)
    assert torch.equal(plus, -minus) and int(plus.abs().sum()) > 0


def test_perturb_restore_is_exact_and_stays_in_range():
    _, backend = new_runtime()
    before = fingerprint(backend)
    names = [g["name"] for g in backend.engine("info")]
    backend.engine("perturb", seed=5, sigma=3.0, active=names)
    assert fingerprint(backend) != before
    assert all(0 <= int(c.min()) and int(c.max()) <= 15 for c in backend.codes.values())
    with pytest.raises(RuntimeError):
        backend.engine("update", coeffs=[[5, 1.0]], sigma=3.0, alpha=0.1, active=names)
    backend.engine("restore")
    assert fingerprint(backend) == before


def test_qes_improves_the_toy_model():
    rt, _ = new_runtime(TOY_CONFIG, fp_every=0)
    before = rt.report("val")
    train(rt, 30, **QUIET)
    after = rt.report("val")
    assert after["reward"] > before["reward"] + 0.15
    assert rt.evals["es"] == 30 * 16 * 256 and rt.evals["agent"] == 0


def test_only_active_groups_change():
    rt, backend = new_runtime(replace(CFG, active=("layers.1.*", "layers.3.*")))
    before = {n: c.clone() for n, c in backend.codes.items()}
    for _ in range(4):
        rec = rt.es_step()
    assert rec["n_active"] == 2
    changed = {n for n, c in backend.codes.items() if not torch.equal(c, before[n])}
    assert changed == {"layers.1.weight", "layers.3.weight"}


def test_train_batch_limits_and_varies_the_examples_scored():
    rt, _ = new_runtime(replace(CFG, train_batch=32))
    for _ in range(3):
        rec = rt.es_step()
    assert rec["train_batch"] == 32 and rt.evals["es"] == 3 * 8 * 32
    first, second = rt._train_indices(0, 32), rt._train_indices(1, 32)
    assert len(first) == 32 and first != second and first == rt._train_indices(0, 32)


def test_random_phase_is_used_only_for_the_first_update_of_a_run():
    """A group that joins later must not get the large first-step kick, or layer choice confounds step size."""
    engine = QESEngine(DictStore(mid_codes("a", "b")))
    first = engine.update(noise_coeffs(0), 0.3, 0.01, ["a"])["changed"]
    later = engine.update(noise_coeffs(1), 0.3, 0.01, ["b"])["changed"]
    assert first > 200 and later < first / 5

    quiet = QESEngine(DictStore(mid_codes("a", "b")))
    quiet.configure(phase="zero")
    assert quiet.update(noise_coeffs(0), 0.3, 0.01, ["a"])["changed"] < first / 5


def test_per_group_streams_reach_the_update():
    for streams, same in (("shared", True), ("per_group", False)):
        codes = mid_codes("a", "b")
        engine = QESEngine(DictStore(codes))
        engine.configure(streams=streams, phase="zero")
        for k in range(3):
            assert engine.update(noise_coeffs(k), 0.3, 0.2, ["a", "b"])["changed"] > 0
        assert torch.equal(codes["a"], codes["b"]) is same


def test_engine_refuses_to_continue_after_a_partial_update():
    class Flaky(DictStore):
        fail_on = None

        def write(self, name, codes):
            if name == self.fail_on:
                raise KeyboardInterrupt
            super().write(name, codes)

    store = Flaky(mid_codes("a", "b"))
    engine = QESEngine(store)
    store.fail_on = "a"  # fails before anything was written: nothing is inconsistent
    with pytest.raises(KeyboardInterrupt):
        engine.update(noise_coeffs(0), 0.3, 0.2, ["a", "b"])
    assert len(engine.history) == 0 and engine.fingerprint()

    store.fail_on = "b"  # fails after `a` was written
    with pytest.raises(KeyboardInterrupt):
        engine.update(noise_coeffs(0), 0.3, 0.2, ["a", "b"])
    for call in (engine.fingerprint, engine.info, lambda: engine.update(noise_coeffs(1), 0.3, 0.2, ["a"])):
        with pytest.raises(EngineBroken):
            call()


def test_engine_rejects_updates_that_would_corrupt_state():
    engine = QESEngine(DictStore(mid_codes("a")))
    start = engine.fingerprint()
    with pytest.raises(ValueError):
        engine.update([(5, float("nan")), (-5, 0.0)], 0.3, 0.01, ["a"])
    with pytest.raises(ValueError):
        engine.update(noise_coeffs(0), 0.3, 0.01, ["a", "a"])
    engine.edit("a", [0, 1], [0, 1], delta=1)
    with pytest.raises(RuntimeError):
        engine.update(noise_coeffs(0), 0.3, 0.01, ["a"])  # an undo copy is open
    engine.rollback()
    assert engine.fingerprint() == start and len(engine.history) == 0


def test_fingerprint_sees_changes_a_plain_weighted_sum_would_miss():
    def fp(row):
        return QESEngine(DictStore({"a": torch.tensor([row], dtype=torch.uint8)})).fingerprint()

    assert 8 * 1 + 8 * 2 == 6 * 1 + 9 * 2
    assert fp([8, 8]) != fp([6, 9])


def test_toy_backend_supports_8_bit_codes():
    backend = ToyBackend(bits=8)
    assert max(int(c.max()) for c in backend.codes.values()) > 127
    stats = backend.engine("stats", names=["layers.0.weight"])[0]
    assert len(stats["code_hist"]) == 256 and sum(stats["code_hist"]) == stats["n_params"]


#### ---- the five operations ---- ####


def test_agent_changes_are_pending_until_committed():
    rt, backend = new_runtime()
    edit = {"group": "layers.0.weight", "rows": [0, 2], "cols": [0, 3], "delta": 1}
    backend.codes["layers.0.weight"][0:2, 0:3] = 7  # make sure +1 stays in range

    start = fingerprint(backend)
    assert rt.call("configure", {"optimizer": {"sigma": 0.05, "alpha": 0.005, "active": ["layers.0.*"]},
                                 "edit": edit})["ok"]
    assert rt.cfg.sigma == 0.05 and fingerprint(backend) != start
    with pytest.raises(RuntimeError):
        rt.es_step()
    assert rt.call("evaluate", {"split": "val", "n": 32})["n"] == 32
    assert rt.call("revert")["reverted"] == {"optimizer": True, "edits": 1}
    assert rt.cfg.sigma == 0.2 and fingerprint(backend) == start

    rt.call("configure", {"edit": edit})
    assert rt.call("commit")["committed"] == {"optimizer": False, "edits": 1}
    assert rt.call("inspect", {"what": "codes", "group": "layers.0.weight", "rows": [0, 2], "cols": [0, 3]})["codes"] \
        == [[8, 8, 8], [8, 8, 8]]
    assert [r["k"] for r in rt.journal.records] == ["meta", "engine", "fp", "edit"]
    assert rt.evals == {"es": 0, "agent": 32, "report": 0}
    assert rt.agent_calls == 6 and rt.agent_errors == 0


W = {"group": "layers.0.weight", "rows": [0, 1], "cols": [0, 1]}
BAD_REQUESTS = [
    ("train", {}),
    ("inspect", ["groups"]),
    ("inspect", {"what": "gradients"}),
    ("inspect", {"what": ["groups"]}),
    ("inspect", {"what": "groups", "match": 5}),
    ("inspect", {"what": "groups", "match": []}),
    ("inspect", {"what": "groups", "unexpected": 1}),
    ("inspect", {"what": "codes", "group": "layers.0.weight"}),
    ("inspect", {"what": "codes", **W, "rows": ["a", "b"]}),
    ("inspect", {"what": "codes", **W, "rows": [0.0, 1.0]}),
    ("inspect", {"what": "codes", **W, "rows": [0, 1, 2]}),
    ("inspect", {"what": "codes", **W, "group": 3}),
    ("inspect", {"what": "codes", "group": "layers.1.weight", "rows": [0, 64], "cols": [0, 64 + 1]}),
    ("inspect", {"what": "trajectory", "last": 0}),
    ("inspect", {"what": "trajectory", "last": None}),
    ("inspect", {"what": "failures", "n": "many"}),
    ("configure", {}),
    ("configure", {"optimizer": []}),
    ("configure", {"optimizer": {"decay": 0.5}}),
    ("configure", {"optimizer": {"sigma": "0.1"}}),
    ("configure", {"optimizer": {"sigma": None}}),
    ("configure", {"optimizer": {"sigma": True}}),
    ("configure", {"optimizer": {"sigma": float("inf")}}),
    ("configure", {"optimizer": {"sigma": float("nan")}}),
    ("configure", {"optimizer": {"sigma": 100}}),
    ("configure", {"optimizer": {"sigma": 10**400}}),
    ("configure", {"edit": {**W, "values": [[2**70]]}}),
    ("configure", {"optimizer": {"alpha": 1e6}}),
    ("configure", {"optimizer": {"alpha": 0}}),
    ("configure", {"optimizer": {"population": 2}}),
    ("configure", {"optimizer": {"population": 7}}),
    ("configure", {"optimizer": {"population": 8.5}}),
    ("configure", {"optimizer": {"population": 10**9}}),
    ("configure", {"optimizer": {"train_batch": 0}}),
    ("configure", {"optimizer": {"train_batch": 8.5}}),
    ("configure", {"optimizer": {"active": ["no.such.*"]}}),
    ("configure", {"optimizer": {"active": [3]}}),
    ("configure", {"edit": "layers.0.weight"}),
    ("configure", {"edit": {**W, "delta": 99}}),
    ("configure", {"edit": {**W, "delta": 2**32 + 1}}),
    ("configure", {"edit": {**W, "delta": 0.5}}),
    ("configure", {"edit": {**W, "values": [[1.9]]}}),
    ("configure", {"edit": {**W, "values": [[2**40]]}}),
    ("configure", {"edit": {**W, "values": [[1, 2]]}}),
    ("configure", {"edit": {**W, "values": 3}}),
    ("configure", {"edit": {**W, "values": [[1]], "delta": 1}}),
    ("configure", {"edit": {**W, "group": "nope", "delta": 1}}),
    # a valid setting together with an invalid edit must not half-apply
    ("configure", {"optimizer": {"sigma": 0.1}, "edit": {**W, "delta": 99}}),
    ("evaluate", {"split": "test"}),
    ("evaluate", {"split": ["val"]}),
    ("evaluate", {"n": 0}),
    ("evaluate", {"n": -5}),
    ("evaluate", {"n": None}),
    ("evaluate", {"num": 4}),
    ("commit", {"force": True}),
    ("revert", {"all": True}),
]


@pytest.mark.parametrize("op, args", BAD_REQUESTS, ids=lambda v: str(v)[:40])
def test_bad_requests_are_refused_without_effect(op, args):
    rt, backend = new_runtime()
    start = fingerprint(backend)
    result = rt.call(op, args)
    assert result["ok"] is False and result["error"]
    assert not rt.has_pending and rt.cfg == CFG and fingerprint(backend) == start
    assert rt.evals["agent"] == 0 and rt.agent_errors == 1
    rt.es_step()  # and the run goes on


def test_integral_floats_are_accepted_as_integers():
    rt, _ = new_runtime()
    assert rt.call("configure", {"optimizer": {"population": 12.0, "train_batch": 16.0}})["ok"]
    assert rt.call("commit")["ok"]
    assert rt.cfg.population == 12 and isinstance(rt.cfg.population, int)
    assert rt.es_step()["population"] == 12


def test_inspect_reports_groups_trajectory_and_failures():
    rt, _ = new_runtime()
    for _ in range(3):
        rt.es_step()
    groups = rt.call("inspect", {"what": "groups", "match": "layers.2.*"})["groups"]
    assert len(groups) == 1 and sum(groups[0]["code_hist"]) == groups[0]["n_params"] == 64 * 64
    assert groups[0]["updates"] == 3
    assert len(rt.call("inspect", {"what": "trajectory"})["trajectory"]) == 3
    assert [r["it"] for r in rt.call("inspect", {"what": "trajectory", "last": 1})["trajectory"]] == [2]
    rt.call("evaluate", {"split": "val", "n": 64})
    failures = rt.call("inspect", {"what": "failures", "n": 3})["failures"]
    assert 0 < len(failures) <= 3 and failures[0]["label"] != failures[0]["predicted"]
    assert rt.call("inspect", {"what": "config"})["config"]["population"] == 8


#### ---- journal ---- ####


def test_journal_replay_reproduces_the_weights(tmp_path):
    cfg = replace(CFG, streams="per_group")  # non-default engine settings and seed, so they must be replayed too
    rt, backend = new_runtime(cfg, seed=3, run_dir=tmp_path, fp_every=3)
    script = Scripted({
        4: [("configure", {"optimizer": {"alpha": 0.02, "active": ["layers.0.*", "layers.2.*"]},
                           "edit": {"group": "layers.2.weight", "rows": [0, 1], "cols": [0, 4],
                                    "values": [[0, 15, 0, 15]]}}),
            ("commit", {})],
        8: [("configure", {"edit": {"group": "layers.3.weight", "rows": [0, 2], "cols": [0, 2],
                                    "values": [[0, 15], [15, 0]]}}),
            ("evaluate", {"split": "val", "n": 16})],  # never committed: the loop must revert it
    })
    train(rt, 10, script, agent_every=4, **QUIET)
    assert rt.cfg.alpha == 0.02 and not rt.has_pending
    assert backend.codes["layers.3.weight"][0:2, 0:2].tolist() != [[0, 15], [15, 0]]
    final = fingerprint(backend)

    records = Journal.load(tmp_path / "journal.jsonl")
    kinds = [r["k"] for r in records]
    assert kinds[:3] == ["meta", "engine", "fp"] and kinds[-1] == "end"
    assert kinds.count("es") == 10 and kinds.count("edit") == 1 and kinds.count("config") == 1
    assert records[0]["seed"] == 3 and records[0]["config"]["streams"] == "per_group"

    fresh, _ = make_toy(0)
    # the base model, after iterations 3, 6 and 9, and at the end
    assert replay(records, fresh.engine) == {"verified": 5, "iterations": 10, "ended": True}
    assert fingerprint(fresh) == final

    def must_diverge(altered, base_seed=0):
        with pytest.raises(ReplayMismatch) as err:
            replay(altered, make_toy(base_seed)[0].engine)
        return str(err.value)

    assert "base model" in must_diverge(records, base_seed=1)
    must_diverge([r for r in records if r["k"] != "edit"])
    must_diverge([r for r in records if r["k"] != "engine"])
    must_diverge([dict(r, alpha=r["alpha"] * 2) if r["k"] == "es" and r["it"] == 5 else r for r in records])

    # This prefix ends one step after the second weight checksum.
    assert replay(records[:8], make_toy(0)[0].engine) == {"verified": 2, "iterations": 4, "ended": False}


def test_an_existing_run_is_never_overwritten_by_accident(tmp_path):
    rt, _ = new_runtime(run_dir=tmp_path)
    train(rt, 2, **QUIET)
    journal, metrics = tmp_path / "journal.jsonl", tmp_path / "metrics.jsonl"
    saved = journal.read_bytes()

    with pytest.raises(FileExistsError):
        new_runtime(run_dir=tmp_path)
    with pytest.raises(ValueError):
        new_runtime(replace(CFG, population=7), run_dir=tmp_path, overwrite=True)  # rejected before any write
    assert journal.read_bytes() == saved and len(metrics.read_text().splitlines()) == 2

    new_runtime(run_dir=tmp_path, overwrite=True)
    assert [r["k"] for r in Journal.load(journal)] == ["meta", "engine", "fp"] and metrics.read_text() == ""


#### ---- safeguards ---- ####


def test_settings_that_cannot_learn_are_rejected():
    for bad in (replace(CFG, population=2), replace(CFG, sigma=0.0), replace(CFG, alpha=1.0)):
        with pytest.raises(ValueError):
            new_runtime(bad)
    with pytest.raises(ValueError):
        new_runtime(seed=-1)


def test_a_non_finite_reward_stops_the_run_before_it_touches_the_weights():
    rt, backend = new_runtime()
    start, score, calls = fingerprint(backend), rt.task.score, {"n": 0}

    def sometimes_infinite(example, output):
        calls["n"] += 1
        return (float("-inf"), False) if calls["n"] == 5 else score(example, output)

    rt.task.score = sometimes_infinite
    with pytest.raises(RuntimeError, match="non-finite"):
        rt.es_step()
    assert rt.it == 0 and fingerprint(backend) == start and "es" not in [r["k"] for r in rt.journal.records]


def test_memory_budget_stops_an_es_step_before_the_update():
    backend, task = make_toy(0)
    model_bytes = backend.memory()[0]
    tight = MemoryBudget(limit_bytes=int(model_bytes * 1.5))
    rt = Runtime(backend, task, CFG, budget=tight)
    start = fingerprint(backend)
    with pytest.raises(MemoryBudgetExceeded):
        rt.es_step()  # every group is perturbed, so the restore copies double the footprint
    assert rt.it == 0 and fingerprint(backend) == start and rt.trajectory == []
    assert "es" not in [r["k"] for r in rt.journal.records] and rt.evals["es"] > 0

    backend, task = make_toy(0)
    rt = Runtime(backend, task, replace(CFG, active=("layers.3.*",)), budget=tight)
    record = rt.es_step()  # one small group fits
    assert record["peak_gib"] * 1024**3 < model_bytes * 1.5 and record["over_base_gib"] > 0


def test_an_agent_operation_over_budget_is_refused_and_rolled_back():
    backend, task = make_toy(0)
    model_bytes = backend.memory()[0]
    rt = Runtime(backend, task, replace(CFG, active=("layers.3.*",)),
                 budget=MemoryBudget(limit_bytes=int(model_bytes * 1.2)))
    start = fingerprint(backend)
    big_edit = {"group": "layers.1.weight", "rows": [0, 1], "cols": [0, 1], "values": [[0]]}
    backend.codes["layers.1.weight"][0, 0] = 9
    start = fingerprint(backend)
    result = rt.call("configure", {"edit": big_edit})  # the undo copy of that layer does not fit
    assert result["ok"] is False and "budget" in result["error"]
    assert not rt.has_pending and fingerprint(backend) == start and rt.budget_refusals == 1
    assert rt.es_step()["budget_refusals"] == 1


def test_scripted_fails_loudly():
    rt, _ = new_runtime()
    with pytest.raises(ValueError, match=r"\[12\]"):  # iteration 12 does not exist in a 12-iteration run
        train(rt, 12, Scripted({0: [], 5: [], 12: []}), agent_every=10, **QUIET)

    late = Scripted({0: [], 5: [("configure", {"optimizer": {"active": ["layers.0.*"]}}), ("commit", {})]})
    rt, _ = new_runtime()
    train(rt, 12, late, agent_every=10, **QUIET)  # runs at the first turn at or after iteration 5, which is 10
    assert [r["n_active"] for r in rt.trajectory] == [4] * 10 + [1] * 2 and late.unfired() == []
    with pytest.raises(RuntimeError, match=r"\[11\] never ran"):
        train(new_runtime()[0], 12, Scripted({11: []}), agent_every=10, **QUIET)

    typo = Scripted({0: [("configure", {"optimizer": {"active": ["layer.0.*"]}}), ("commit", {})]})
    with pytest.raises(RuntimeError, match="no parameter group matches"):
        train(new_runtime()[0], 2, typo, agent_every=2, **QUIET)

    acted = Scripted({0: [("configure", {"optimizer": {"active": ["layers.0.*"]}}), ("commit", {})]})
    rt, _ = new_runtime()
    train(rt, 2, acted, agent_every=2, **QUIET)
    assert [r["n_active"] for r in rt.trajectory] == [1, 1]  # the agent acts before the first step


def test_max_evals_stops_training_and_closes_the_journal():
    rt, _ = new_runtime(replace(CFG, train_batch=32))
    per_step = 8 * 32
    train(rt, 50, max_evals=3 * per_step, **QUIET)
    assert rt.it == 3 and rt.evals["es"] == 3 * per_step
    assert rt.journal.records[-1]["k"] == "end"
