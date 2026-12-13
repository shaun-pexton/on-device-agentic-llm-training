"""What the optimizer's recent steps add up to (`inspect optimizer`), and directions with per-weight signs."""
import json
from statistics import NormalDist
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from agentzo import Runtime, train
from agentzo import codes as C
from agentzo.agent_llm import LLMAgent, _brief_settings
from agentzo.backends.marlin_layout import MarlinLayout, scale_perms
from agentzo.backends.toy import TOY_CONFIG, make_toy
from agentzo.journal import replay
from agentzo.loop import Scripted
from agentzo.qes import DictStore, QESEngine, pair_seeds

from test_search_and_layout import reference_marlin

CFG = replace(TOY_CONFIG, population=8, train_batch=32)
L0, L1 = "layers.0.weight", "layers.1.weight"  # [64, 32] and [64, 64]
QUIET = {"log": lambda _: None}


def runtime(cfg=CFG, **kwargs):
    backend, task = make_toy(0)
    return Runtime(backend, task, cfg, **kwargs), backend


def noisy_updates(engine, group, steps, sigma=1.0, alpha=0.05, directions=None, seed=0):
    """Updates with random coefficients (no signal), plus optional `directions` applied every step with their coefficients."""
    gen = torch.Generator().manual_seed(seed)
    for it in range(steps):
        coeffs = [[s, float(torch.randn(1, generator=gen))] for s in pair_seeds(seed, it, 8)[::2]]
        coeffs = [c for s, v in coeffs for c in ([s, v], [-s, -v])]
        engine.update(coeffs, sigma=sigma, alpha=alpha, active=[group],
                      **({"directions": directions} if directions else {}))


def test_steps_that_are_pure_noise_look_like_noise():
    engine = QESEngine(DictStore({"a": torch.full((64, 64), 8, dtype=torch.uint8)}))
    noisy_updates(engine, "a", 40)
    out = engine.history_stats("a")
    assert out["steps"] == 40 and out["trained_frac"] > 0.99
    assert abs(out["z_abs_mean"] - 0.80) < 0.05 and abs(out["z_over_2_frac"] - 0.046) < 0.02
    for key in ("rows", "cols"):
        assert out[key]["noise_max"] == round(NormalDist().inv_cdf(1 - 1 / 128), 2)  # 64 channels: 2.42
        assert abs(out[key]["top"][0][1]) < out[key]["noise_max"] + 1.0


def test_a_consistent_push_stands_out():
    engine = QESEngine(DictStore({"a": torch.full((64, 64), 8, dtype=torch.uint8)}))
    # a direction that every step finds better pushes rows 10-11, cols 0-31 up, on top of noise
    push = [{"windows": [{"group": "a", "rows": [10, 12], "cols": [0, 32], "delta": 1}], "coeff": 4.0}]
    noisy_updates(engine, "a", 30, alpha=0.01, directions=push)  # small steps: the codes stay inside 0..15
    out = engine.history_stats("a", top=2, rows=[10, 11], cols=[0, 4])
    assert sorted(r for r, _ in out["rows"]["top"]) == [10, 11]
    assert all(score > out["rows"]["noise_max"] for _, score in out["rows"]["top"])
    assert min(out["at"]["z"][0]) > 2 and len(out["at"]["push"][0]) == 4
    pushed = engine.history_stats("a", rows=[10, 12], cols=[0, 32])["at"]["z"]
    assert all(v > 2 for row in pushed for v in row)
    elsewhere = engine.history_stats("a", rows=[40, 42], cols=[0, 32])["at"]["z"]
    assert sum(abs(v) >= 2 for row in elsewhere for v in row) < 12  # noise reaches |z| >= 2 about 5% of the time


def test_the_pending_part_is_the_residual_the_next_update_starts_from():
    engine = QESEngine(DictStore({"a": torch.full((16, 16), 8, dtype=torch.uint8)}))
    noisy_updates(engine, "a", 12, sigma=0.5, alpha=0.2)
    _, _, residual, steps = engine._history_sums("a")
    codes = engine.store.read("a").to(torch.int32)
    past = [{"coeffs": h["coeffs"], "sigma": h["sigma"], "alpha": h["alpha"]} for h in engine.history]
    expected = C.replay_residual(codes, past, 4, engine.decay, lambda s: C.group_seed(s, "a", engine.streams))
    assert steps == 12 and torch.equal(residual, expected)


def test_channel_scores_on_the_marlin_layout_match_a_full_index(upstream):
    from agentzo.backends.vllm_store import WorkerCodeStore

    k, n = 64, 128
    w = torch.randint(2, 14, (k, n), generator=torch.Generator().manual_seed(5))
    module = SimpleNamespace(qweight=reference_marlin(w, 4),
                             scales=torch.rand(2, n).reshape(-1, 64)[:, scale_perms()[0]].reshape(-1, n))
    engine = QESEngine(WorkerCodeStore(upstream.Worker({"layer": module})))
    noisy_updates(engine, "layer", 10)
    out = engine.history_stats("layer", top=5)
    total, squares, _, _ = engine._history_sums("layer")
    z = engine._consistency(total, squares).reshape(-1)[MarlinLayout(k, n, 4).index((0, n), (0, k))].double()
    trained = (squares.reshape(-1)[MarlinLayout(k, n, 4).index((0, n), (0, k))] > 0).double()
    rows = z.sum(1) / trained.sum(1).clamp_min(1).sqrt()
    cols = z.sum(0) / trained.sum(0).clamp_min(1).sqrt()
    for key, scores in (("rows", rows), ("cols", cols)):
        expected = torch.topk(scores.abs(), 5).indices.tolist()
        assert [i for i, _ in out[key]["top"]] == expected
        assert [s for _, s in out[key]["top"]] == pytest.approx([float(scores[i]) for i in expected], abs=0.006)


def test_inspect_optimizer_through_the_runtime_and_its_limits():
    rt, _ = runtime(replace(CFG, active=(L0, L1)))
    for _ in range(4):
        rt.es_step()
    out = rt.call("inspect", {"what": "optimizer", "group": L1, "rows": [0, 4], "cols": [0, 8], "top": 3})
    assert out["ok"] and out["optimizer"]["steps"] == 4 and len(out["optimizer"]["rows"]["top"]) == 3
    assert len(out["optimizer"]["at"]["z"]) == 4 and len(out["optimizer"]["at"]["z"][0]) == 8
    assert rt.evals["agent"] == 0  # free in evaluations
    for args, error in (({"group": "nope"}, "must name one"), ({"group": L1, "rows": [0, 4]}, "both rows and cols"),
                        ({"group": L1, "rows": [0, 64], "cols": [0, 64]}, "at most 512"),
                        ({"group": L1, "top": 99}, "between 1 and 32")):
        refused = rt.call("inspect", {"what": "optimizer", **args})
        assert not refused["ok"] and error in refused["error"], refused
    idle = rt.call("inspect", {"what": "optimizer", "group": "layers.3.weight"})
    assert idle["ok"] and idle["optimizer"]["steps"] == 0 and "note" in idle["optimizer"]


def signed(group=L1, rows=(0, 4), cols=(0, 64), delta=1, signs="+-0+" * 64):
    return {"group": group, "rows": list(rows), "cols": list(cols), "delta": delta, "signs": signs}


def test_a_signed_direction_is_journaled_with_its_signs_and_replays_exactly(tmp_path):
    script = Scripted({4: [("configure", {"optimizer": {"directions": [{"windows": [signed()]}]}}), ("commit", {})]})
    rt, backend = runtime(replace(CFG, active=(L1,)), run_dir=tmp_path / "run", fp_every=1)
    train(rt, 9, script, agent_every=1, **QUIET)
    (window,) = rt.cfg.directions[0]["windows"]
    assert window == signed()
    steps = [r for r in rt.journal.records if r["k"] == "es"]
    assert all(s["directions"][0]["windows"][0]["signs"] == window["signs"] for s in steps[4:])
    config = next(r for r in rt.journal.records if r["k"] == "config")
    assert config["directions"][0]["windows"][0]["signs"] == window["signs"]
    rt.close()

    fresh, _ = make_toy(0)
    assert replay(rt.journal.records, fresh.engine)["verified"] >= 9
    assert all(torch.equal(fresh.codes[n], backend.codes[n]) for n in backend.codes)
    again = Runtime(make_toy(0)[0], make_toy(0)[1], run_dir=tmp_path / "run", resume=True)
    assert again.cfg.directions == rt.cfg.directions
    again.close()


def test_a_signed_direction_moves_each_weight_its_own_way():
    codes = torch.full((4, 4), 8, dtype=torch.uint8)
    engine = QESEngine(DictStore({"a": codes.clone()}))
    win = {"group": "a", "rows": [0, 1], "cols": [0, 4], "delta": 2, "signs": "+-0+"}
    engine.perturb_direction([win], sign=-1)
    assert engine.store.tensors["a"][0].tolist() == [6, 10, 8, 6] and (engine.store.tensors["a"][1:] == 8).all()
    engine.restore()
    engine.configure(phase="zero")
    # alpha / sigma = 0.5 and a mirrored pair counts twice, so a coefficient of 1 moves each weight by its shift
    engine.update([], sigma=0.1, alpha=0.05, active=["a"], directions=[{"windows": [win], "coeff": 1.0}])
    assert engine.store.tensors["a"][0].tolist() == [10, 6, 8, 10]


@pytest.mark.parametrize("window,error", [
    ({**signed(), "follow": 1.0}, "unknown argument"),  # no option derives the signs: the agent writes them
    (signed(rows=(0, 32), signs="+" * 2048), "at most 1024"),
    (signed(signs="+-+"), "256 characters"),
    (signed(signs="0" * 256), "not all 0"),
    (signed(signs="+" * 255 + "x"), "256 characters"),
])
def test_bad_signed_windows_are_refused_without_effect(window, error):
    rt, _ = runtime(replace(CFG, active=(L1,)))
    result = rt.call("configure", {"optimizer": {"directions": [{"windows": [window]}]}, "why": "w"})
    assert not result["ok"] and error in result["error"], result
    assert not rt.has_pending and rt.cfg.directions == ()


def test_the_agent_sees_signs_as_counts_and_how_long_its_trial_has_run(tmp_path):
    settings = {"sigma": 0.1, "directions": [{"windows": [{"group": "g", "rows": [0, 1], "cols": [0, 4],
                                                           "delta": 1, "signs": "++-0"}]}]}
    assert _brief_settings(settings)["directions"][0]["windows"][0]["signs"] == {"+": 2, "-": 1}

    rt, _ = runtime(run_dir=tmp_path / "run")
    assert rt.call("inspect", {"what": "config"})["last_change"] is None
    rt.es_step()
    rt.call("configure", {"optimizer": {"alpha": 0.02}})
    rt.call("commit")
    rt.es_step()
    rt.call("commit")  # Empty commit.
    config = rt.call("inspect", {"what": "config"})
    assert config["last_change"] == {"it": 1, "what": "settings"}
    rt.call("evaluate", {"split": "val", "n": 16})
    rt.es_step()
    assert rt.call("revert", {"to": "best"})["ok"]
    assert rt.call("inspect", {"what": "config"})["last_change"] == {"it": 3, "what": "back to best"}
    rt.close()
    again = Runtime(make_toy(0)[0], make_toy(0)[1], run_dir=tmp_path / "run", resume=True)
    assert again.last_change == {"it": 3, "what": "back to best"}
    again.close()


def test_the_snapshot_gives_the_turn_interval_and_the_last_change():
    class Once:
        def start(self, system, tools):
            return self

        def send(self, *, user=None, tool_results=None):
            seen.append(json.loads(user))
            from agentzo.agent_llm import Reply
            return Reply(text="1. Observed ...", input_tokens=10, output_tokens=5)

    seen = []
    rt, _ = runtime()
    train(rt, 2, LLMAgent(Once(), val_check=0), agent_every=3, **QUIET)
    assert seen[0]["turn_interval_evals"] == 3 * 8 * 32 and seen[0]["last_change"] is None
    assert seen[0]["changes"] == [] and "earlier_changes" not in seen[0]


def test_the_change_log_lists_each_committed_change_with_its_reason_and_the_checks_around_it(tmp_path):
    rt, _ = runtime(replace(CFG, active=(L1,)), run_dir=tmp_path / "run")
    rt.call("evaluate", {"split": "val", "n": 16})  # it 0: the turn's check, before its change
    rt.call("configure", {"optimizer": {"alpha": 0.02}, "why": "bigger steps"})
    rt.call("commit")
    rt.es_step(), rt.es_step()
    rt.call("evaluate", {"split": "val", "n": 16})  # it 2
    rt.call("configure", {"optimizer": {"directions": [{"windows": [signed()]}]}, "why": "a direction"})
    rt.call("commit")
    rt.call("commit")  # Empty commit.
    rt.es_step()
    rt.call("evaluate", {"split": "val", "n": 16})  # it 3
    assert rt.call("revert", {"to": "best", "why": "below best"})["ok"]
    rt.call("configure", {"edit": {"group": L1, "rows": [0, 1], "cols": [0, 2], "delta": 1}, "why": "an edit"})
    rt.call("commit")
    log = rt.call("inspect", {"what": "changes"})
    assert log["ok"] and log["earlier_changes"] == 0
    log = log["changes"]
    assert [c["what"] for c in log] == ["settings", "settings", "back to best", "edit"]
    assert log[0]["set"] == {"alpha": 0.02} and log[0]["why"] == "bigger steps"
    assert log[1]["set"] == {"directions": [{"windows": [{**{k: v for k, v in signed().items() if k != "signs"},
                                                          "signs": {"+": 128, "-": 64}}]}]}
    assert log[2]["why"] == "below best" and log[3] == {"it": 3, "what": "edit", "group": L1, "rows": [0, 1],
                                                       "cols": [0, 2], "why": "an edit", "val_before": log[2]["val_before"],
                                                       "val_after": []}
    acc = [round(e["accuracy"], 3) for e in rt.evaluations]
    assert log[0]["val_before"] == acc[0] and log[0]["val_after"] == [[2, acc[1]]]
    assert log[1]["val_before"] == acc[1] and log[1]["val_after"] == [[3, acc[2]]] and log[2]["val_after"] == []
    rt.close()
    again = Runtime(make_toy(0)[0], make_toy(0)[1], run_dir=tmp_path / "run", resume=True)
    assert again.change_log() == log  # rebuilt from the journal and the logged checks
    again.close()
