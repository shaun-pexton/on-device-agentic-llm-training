"""Addressing weights by channel on the GPU layout (Marlin), and the agent's search settings."""
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from agentzo import Runtime, train
from agentzo.backends.marlin_layout import MarlinLayout, scale_perms, weight_perm
from agentzo.backends.toy import TOY_CONFIG, make_toy
from agentzo.journal import replay
from agentzo.loop import Scripted
from agentzo.qes import DictStore, QESEngine, mirrored_coeffs

QUIET = {"log": lambda _: None}


#### ---- the Marlin layout ---- ####


def reference_marlin(w: torch.Tensor, bits: int, sort=None) -> torch.Tensor:
    """vLLM's reference (marlin_utils_test.marlin_weights), written out independently: tile, reorder, pack.
    Returns the packed int32 tensor vLLM keeps as `qweight`."""
    k, n = w.shape
    if sort is not None:
        w = w[sort]
    q = w.reshape(k // 16, 16, n // 16, 16).permute(0, 2, 1, 3).reshape(k // 16, n * 16)
    q = q.reshape(-1, 1024)[:, weight_perm(bits)].reshape(q.shape).numpy().astype(np.uint32)
    pack = 32 // bits
    packed = np.zeros((q.shape[0], q.shape[1] // pack), dtype=np.uint32)
    for i in range(pack):
        packed |= q[:, i::pack] << (bits * i)
    return torch.from_numpy(packed.astype(np.int32))


def upstream_unpack(qweight: torch.Tensor, bits: int) -> torch.Tensor:
    """The `_unpack_qweight` operation from the original QES implementation."""
    pack, field = 32 // bits, (1 << bits) - 1
    return torch.stack([(qweight >> (bits * i)) & field for i in range(pack)], dim=-1)


@pytest.mark.parametrize("bits,act_order", [(4, False), (4, True), (8, False)])
def test_marlin_layout_finds_every_weight_by_channel(bits, act_order):
    k, n = 64, 192
    gen = torch.Generator().manual_seed(bits + act_order)
    w = torch.randint(0, 1 << bits, (k, n), generator=gen)  # checkpoint order: [inputs, outputs]
    sort = torch.randperm(k, generator=gen) if act_order else None
    native = upstream_unpack(reference_marlin(w, bits, sort), bits)
    layout = MarlinLayout.from_packed(tuple(reference_marlin(w, bits, sort).shape), bits, sort)
    assert native.shape == layout.native_shape and layout.matrix_shape == [n, k]
    assert torch.equal(layout.to_native(w), native)

    matrix = w.t()  # [outputs, inputs], as the agent sees it
    flat = native.reshape(-1)
    for rows, cols in [((0, n), (0, k)), ((5, 70), (3, 40)), ((63, 65), (15, 17)), ((191, 192), (0, 1))]:
        assert torch.equal(flat[layout.index(rows, cols)], matrix[rows[0]:rows[1], cols[0]:cols[1]])

    row_mask, col_mask = torch.rand(n, generator=gen) < 0.3, torch.rand(k, generator=gen) < 0.5
    expected = layout.to_native((row_mask[None, :] & col_mask[:, None]).to(torch.int64)).bool()
    assert torch.equal(layout.mask(row_mask, col_mask), expected)
    assert torch.equal(layout.mask(row_mask, None), layout.to_native(row_mask[None, :].expand(k, n).long()).bool())


def test_marlin_scales_return_to_checkpoint_order():
    scale_perm, scale_perm_single = scale_perms()
    assert sorted(scale_perm) == list(range(64)) and sorted(scale_perm_single) == list(range(32))
    layout = MarlinLayout(256, 128, 4)
    for groups, table in ((2, scale_perm), (1, scale_perm_single)):
        s = torch.rand(groups, 128)
        marlin = s.reshape(-1, len(table))[:, table].reshape(-1, 128)  # vLLM's marlin_permute_scales
        assert torch.equal(layout.scales_to_matrix(marlin), s.t())


def test_layout_tables_match_vllm_when_it_is_installed():
    utils = pytest.importorskip("vllm.model_executor.layers.quantization.utils.marlin_utils_test")
    from vllm.model_executor.layers.quantization.utils.marlin_utils import get_scale_perms

    for bits in (4, 8):
        assert torch.equal(utils.get_weight_perm(bits).long(), weight_perm(bits))
        w = torch.randint(0, 1 << bits, (64, 128))
        assert torch.equal(utils.marlin_weights(w, 64, 128, bits, utils.get_weight_perm(bits)),
                           reference_marlin(w, bits))
    assert tuple(map(list, get_scale_perms())) == tuple(map(list, scale_perms()))


def test_engine_reads_and_edits_marlin_weights_by_channel(upstream):
    from agentzo.backends.vllm_store import WorkerCodeStore

    k, n = 64, 128
    w = torch.randint(0, 16, (k, n), generator=torch.Generator().manual_seed(3))
    scales = torch.rand(2, n)
    module = SimpleNamespace(qweight=reference_marlin(w, 4),
                             scales=scales.reshape(-1, 64)[:, scale_perms()[0]].reshape(-1, n))
    store = WorkerCodeStore(upstream.Worker({"layer": module}))
    engine = QESEngine(store)
    assert engine.info()[0]["shape"] == [n, k]
    assert engine.read("layer", [10, 12], [30, 34]) == w.t()[10:12, 30:34].tolist()
    got = engine.read_scales("layer", [10, 12], [30, 34])
    assert got["group_size"] == 32 and got["first_group"] == 0 and got["zero_code"] == 8
    assert got["scales"] == [[float(f"{v:.4g}") for v in row] for row in scales.t()[10:12, 0:2].tolist()]

    engine.edit("layer", [10, 11], [30, 33], values=[[0, 15, 7]])
    engine.discard()
    expected = w.t().clone()
    expected[10, 30:33] = torch.tensor([0, 15, 7])
    native = upstream_unpack(module.qweight, 4)
    layout = MarlinLayout(k, n, 4)
    assert torch.equal(native.reshape(-1)[layout.index((0, n), (0, k))], expected)  # nothing else moved

    # a stand-in whose packed shape is not a Marlin layout still trains, but refuses channel addressing
    odd = WorkerCodeStore(upstream.Worker({"odd": SimpleNamespace(qweight=torch.zeros(4, 8, dtype=torch.int32))}))
    with pytest.raises(ValueError, match="not a Marlin layout"):
        QESEngine(odd).read("odd", [0, 1], [0, 1])


#### ---- the search spec ---- ####


CFG = replace(TOY_CONFIG, population=8, train_batch=32)
L0, L1 = "layers.0.weight", "layers.1.weight"


def runtime(cfg=CFG, **kwargs):
    backend, task = make_toy(0)
    return Runtime(backend, task, cfg, **kwargs), backend


def test_focus_moves_only_the_selected_channels():
    rt, backend = runtime(replace(CFG, sigma=1.5, alpha=0.5, active=(L0,),
                                  focus=({"match": L0, "rows": [[0, 8]], "cols": [[4, 20]]},)))
    before = backend.codes[L0].clone()
    for _ in range(4):
        rt.es_step()
    moved = backend.codes[L0] != before
    assert moved[0:8, 4:20].any()
    moved[0:8, 4:20] = False
    assert not moved.any()  # nothing outside the selection moved
    assert rt.journal.records[-1]["plan"] == {L0: {"rows": [[0, 8]], "cols": [[4, 20]]}}


def test_focused_noise_is_the_unfocused_noise_masked():
    full, focused = (QESEngine(DictStore({"a": torch.full((40, 30), 8, dtype=torch.uint8)})) for _ in range(2))
    full.perturb(77, 1.0, ["a"])
    focused.perturb(77, 1.0, ["a"], plan={"a": {"rows": [[5, 9]]}})
    a, b = full.store.tensors["a"].int(), focused.store.tensors["a"].int()
    assert torch.equal(a[5:9], b[5:9]) and (b[:5] == 8).all() and (b[9:] == 8).all()


def test_scale_gives_groups_their_own_noise_size():
    rt, backend = runtime(replace(CFG, sigma=0.5, alpha=0.05, active=(L0, L1),
                                  scale=({"match": L1, "sigma": 4.0, "alpha": 2.0},)))
    assert rt.plan([L0, L1]) == {L1: {"sigma": 2.0, "alpha": 0.1}}
    engine = backend._engine
    sizes = {}
    for name in (L0, L1):
        before = backend.codes[name].clone()
        engine.perturb(5, 0.5, [name], plan=rt.plan([name]) or None)
        sizes[name] = (backend.codes[name].int() - before.int()).abs().float().mean().item()
        engine.restore()
    assert sizes[L1] > 3 * sizes[L0]


def test_a_run_that_changes_its_search_midway_replays_exactly(tmp_path):
    script = Scripted({
        2: [("configure", {"optimizer": {"focus": [{"match": "layers.[01].weight", "rows": [[0, 16]]}],
                                         "scale": [{"match": L1, "sigma": 2, "alpha": 2}], "shaping": "rank"}}),
            ("commit", {})],
        5: [("configure", {"optimizer": {"focus": [], "coeff_clip": 2.0}}), ("commit", {})],
    })
    rt, backend = runtime(run_dir=tmp_path / "run", fp_every=1)
    train(rt, 8, script, agent_every=1, **QUIET)
    plans = [r.get("plan") for r in rt.journal.records if r["k"] == "es"]
    assert plans[:2] == [None, None] and plans[2][L0] == {"rows": [[0, 16]]} and "sigma" in plans[2][L1]
    assert plans[5] == {L1: {"sigma": CFG.sigma * 2, "alpha": CFG.alpha * 2}}

    fresh, _ = make_toy(0)
    result = replay(rt.journal.records, fresh.engine)  # raises at the first weight checksum mismatch
    assert result["verified"] >= 8 and result["iterations"] == 8
    assert all(torch.equal(fresh.codes[n], backend.codes[n]) for n in backend.codes)

    resumed, _ = make_toy(0)  # and a resumed run picks the settings up from the journal
    again = Runtime(resumed, make_toy(0)[1], run_dir=tmp_path / "run", resume=True)
    assert again.cfg.shaping == "rank" and again.cfg.coeff_clip == 2.0 and again.cfg.focus == ()
    again.close()


def test_the_agent_sets_the_search_through_configure():
    rt, _ = runtime()
    ok = rt.call("configure", {"optimizer": {"focus": {"match": L0, "cols": [[0, 4], [10, 12]]}, "shaping": "rank"}})
    assert ok["ok"] and rt.call("commit")["ok"]
    config = rt.call("inspect", {"what": "config"})["config"]
    assert config["focus"] == ({"match": L0, "cols": [[0, 4], [10, 12]]},) and config["shaping"] == "rank"
    assert json.loads(json.dumps(config))["focus"][0]["cols"] == [[0, 4], [10, 12]]


@pytest.mark.parametrize("optimizer,error", [
    ({"focus": [{"match": L0, "rows": [[0, 999]]}]}, "outside layers.0.weight"),
    ({"focus": [{"match": "nothing*", "rows": [[0, 1]]}]}, "no parameter group matches"),
    ({"focus": [{"match": L0}]}, "needs `rows` and/or `cols`"),
    ({"focus": [{"match": L0, "rows": [[3, 3]]}]}, "outside"),
    ({"focus": [{"match": L0, "rows": [[0, 1]], "depth": 2}]}, "unknown argument"),
    ({"scale": [{"match": L0, "alpha": 100}]}, "would exceed its sigma"),
    ({"scale": [{"match": L0, "sigma": 1e9}]}, "between"),
    ({"scale": [{"match": L0}]}, "needs `sigma` and/or `alpha`"),
    ({"shaping": "softmax"}, "shaping must be one of"),
    ({"coeff_clip": 50}, "between"),
])
def test_bad_search_settings_are_refused_without_effect(optimizer, error):
    rt, _ = runtime()
    result = rt.call("configure", {"optimizer": optimizer})
    assert not result["ok"] and error in result["error"], result
    assert not rt.has_pending and rt.cfg == rt._validated(CFG)


def test_rank_shaping():
    seeds = [1, -1, 2, -2, 3, -3, 4, -4]
    fitness = {1: 10.0, -1: 0.0, 2: 0.2, -2: 0.0, 3: 0.1, -3: 0.0, 4: 0.0, -4: 0.0}
    coeffs = dict((s, c) for s, c in mirrored_coeffs(seeds, fitness, 3.0, "rank"))
    assert coeffs[1] > coeffs[2] > coeffs[3] > coeffs[4] and coeffs[-1] == -coeffs[1]
    assert coeffs[1] - coeffs[2] == pytest.approx(coeffs[2] - coeffs[3])  # the outlier counts as one rank
    flat = dict(mirrored_coeffs(seeds, {s: 1.0 for s in seeds}, 3.0, "rank"))
    assert all(c == 0 for c in flat.values())  # no signal, no step
    assert mirrored_coeffs(seeds, fitness, 3.0, "zscore") == mirrored_coeffs(seeds, fitness, 3.0)


#### ---- explicit directions ---- ####


def window(group=L0, rows=(0, 4), cols=(0, 8), delta=1):
    return {"group": group, "rows": list(rows), "cols": list(cols), "delta": delta}


def test_a_direction_shifts_only_its_window_gated_at_the_code_range_and_restores():
    codes = torch.full((16, 12), 8, dtype=torch.uint8)
    codes[0, 0] = 15  # cannot go up
    engine = QESEngine(DictStore({"a": codes.clone()}))
    for sign in (1, -1):
        out = engine.perturb_direction([window("a", (0, 2), (0, 3), 2)], sign=sign)
        now = engine.store.tensors["a"].int()
        expect = codes.int().clone()
        expect[0:2, 0:3] += 2 * sign
        if sign == 1:
            expect[0, 0] = 15  # the shift would leave the range, so it is dropped
        assert torch.equal(now, expect) and out["changed"] == (5 if sign == 1 else 6)
        engine.restore()
        assert torch.equal(engine.store.tensors["a"], codes)


def test_an_update_moves_along_a_direction_by_its_coefficient():
    engine = QESEngine(DictStore({"a": torch.full((16, 12), 8, dtype=torch.uint8)}))
    engine.configure(phase="zero")
    # alpha / sigma = 0.5 and a mirrored pair counts twice, so a coefficient of 1 moves the window by delta
    engine.update([], sigma=0.1, alpha=0.05, active=["a"],
                  directions=[{"windows": [window("a", (2, 4), (0, 12), -1)], "coeff": 1.0}])
    after = engine.store.tensors["a"].int()
    assert (after[2:4] == 7).all() and (after[:2] == 8).all() and (after[4:] == 8).all()
    with pytest.raises(ValueError, match="not active"):
        QESEngine(DictStore({"a": torch.zeros(4, 4, dtype=torch.uint8), "b": torch.zeros(4, 4, dtype=torch.uint8)})
                  ).update([], 0.1, 0.05, ["a"], directions=[{"windows": [window("b", (0, 1), (0, 1))], "coeff": 1}])


def test_directions_are_scored_every_iteration_charged_and_replayed_exactly(tmp_path):
    directions = ({"windows": [window(L0, (0, 8), (0, 16), 1)]},
                  {"windows": [window(L1, (8, 16), (0, 64), -1), window(L1, (0, 2), (0, 8), 2)]})
    script = Scripted({
        2: [("configure", {"optimizer": {"directions": list(directions)}}), ("commit", {})],
        5: [("configure", {"optimizer": {"directions": []}}), ("commit", {})],
    })
    rt, backend = runtime(run_dir=tmp_path / "run", fp_every=1)
    train(rt, 7, script, agent_every=1, **QUIET)
    steps = [r for r in rt.journal.records if r["k"] == "es"]
    assert [len(r.get("directions") or []) for r in steps] == [0, 0, 2, 2, 2, 0, 0]
    assert [w["group"] for w in steps[3]["directions"][1]["windows"]] == [L1, L1]
    evals = [r["evals_es"] for r in steps]
    per_step = [b - a for a, b in zip([0] + evals, evals)]
    assert per_step == [8 * 32] * 2 + [(8 + 4) * 32] * 3 + [8 * 32] * 2  # each direction is one more pair
    assert all(c == -c2 for s, c in steps[3]["coeffs"] for s2, c2 in steps[3]["coeffs"] if s2 == -s)
    records = [r for r in map(json.loads, (tmp_path / "run" / "metrics.jsonl").read_text().splitlines())
               if r["kind"] == "es"]
    assert len(records[3]["direction_coeffs"]) == 2 and records[0]["direction_coeffs"] == []

    fresh, _ = make_toy(0)
    result = replay(rt.journal.records, fresh.engine)  # raises at the first weight checksum mismatch
    assert result["verified"] >= 7 and all(torch.equal(fresh.codes[n], backend.codes[n]) for n in backend.codes)


def test_directions_survive_a_resume(tmp_path):
    script = Scripted({0: [("configure", {"optimizer": {"directions": [{"windows": [window()]}]}}), ("commit", {})]})
    rt, _ = runtime(run_dir=tmp_path / "run")
    train(rt, 2, script, agent_every=1, **QUIET)
    rt.close()
    again = Runtime(make_toy(0)[0], make_toy(0)[1], run_dir=tmp_path / "run", resume=True)
    assert again.cfg.directions == ({"windows": [window()]},) and again.step_evals() == (8 + 2) * 32
    again.close()


@pytest.mark.parametrize("directions,error", [
    ([{"windows": [window(L1)]}], "is not active"),
    ([{"windows": [window(delta=0)]}], "non-zero"),
    ([{"windows": [window(delta=9)]}], "between"),
    ([{"windows": [window(rows=(0, 999))]}], "outside"),
    ([{"windows": [window(rows=(0, 64), cols=(0, 32))] * 1, "extra": 1}], "unknown argument"),
    ([{"windows": []}], "1 to 4 windows"),
    ([{"windows": [window()]}] * 9, "at most 8"),
    ([{"windows": [{"group": "nope", "rows": [0, 1], "cols": [0, 1], "delta": 1}]}], "unknown group"),
])
def test_bad_directions_are_refused_without_effect(directions, error):
    rt, _ = runtime(replace(CFG, active=(L0,)))
    result = rt.call("configure", {"optimizer": {"directions": directions}})
    assert not result["ok"] and error in result["error"], result
    assert not rt.has_pending and rt.cfg.directions == ()


def test_changing_active_away_from_a_directions_group_needs_the_directions_cleared():
    rt, _ = runtime()
    assert rt.call("configure", {"optimizer": {"directions": [{"windows": [window(L1)]}]}})["ok"]
    assert rt.call("commit")["ok"]
    refused = rt.call("configure", {"optimizer": {"active": [L0]}})
    assert not refused["ok"] and "is not active" in refused["error"]
    assert rt.call("configure", {"optimizer": {"active": [L0], "directions": []}})["ok"]
