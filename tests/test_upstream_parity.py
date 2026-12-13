"""Compare agentzo's optimizer with Xu et al.'s QES implementation on the CPU.

The tests run the original perturb, restore and update operations on stand-in modules. For the same operations,
agentzo's QES optimizer must produce bit-identical weights using the GPU backend's adapter (WorkerCodeStore).
"""
import copy

import numpy as np
import pytest
import torch

from agentzo import codes as C
from agentzo.backends.vllm_store import WorkerCodeStore
from agentzo.qes import QESEngine

from conftest import packed_modules

SHAPES = {"a.q_proj": (12, 16), "a.mlp": (40, 16), "b.q_proj": (12, 16)}


def coeffs_for(step: int, pairs: int = 6):
    rng = np.random.default_rng(step)
    out = []
    for s, c in zip(rng.integers(1, 2**30, size=pairs).tolist(), rng.normal(size=pairs).tolist()):
        out += [(int(s), float(c)), (-int(s), -float(c))]
    return out


def engine_over(upstream, modules, **cfg) -> QESEngine:
    engine = QESEngine(WorkerCodeStore(upstream.Worker(modules)))
    engine.configure(**cfg)
    return engine


@pytest.mark.parametrize("seed", [7, -7, 123456789, -1])
def test_noise_matches_upstream(upstream, seed):
    round_seed = seed + 12345 if seed >= 0 else -(abs(seed) + 12345)
    theirs = upstream.full._get_stochastic_perturbation((64, 48), torch.device("cpu"), seed, 0.7, round_seed, 4)
    ours = C.stochastic_perturbation((64, 48), torch.device("cpu"), seed, 0.7, 4)
    assert torch.equal(theirs, ours)
    assert int(ours.abs().sum()) > 0


def test_perturb_and_restore_match_upstream(upstream):
    base = packed_modules(SHAPES, seed=1)
    theirs, ours = copy.deepcopy(base), copy.deepcopy(base)
    worker = upstream.Worker(theirs)
    engine = engine_over(upstream, ours)
    for seed in (99, -99):
        worker.perturb_self_weights(seed, 0.5)
        engine.perturb(seed, 0.5, list(SHAPES))
        for name in SHAPES:
            assert torch.equal(theirs[name].qweight, ours[name].qweight)
            assert not torch.equal(ours[name].qweight, base[name].qweight)
        worker.restore_self_weights(seed, 0.5)
        engine.restore()
        for name in SHAPES:
            assert torch.equal(theirs[name].qweight, base[name].qweight)
            assert torch.equal(ours[name].qweight, base[name].qweight)


def test_seed_replay_updates_match_upstream(upstream, monkeypatch):
    # The original implementation draws the first residual phase from the global RNG. Fix it at zero in both.
    monkeypatch.setattr(torch, "rand_like", lambda t, dtype=None: torch.full(t.shape, 0.5, dtype=dtype))
    base = packed_modules(SHAPES, seed=2)
    theirs, ours = copy.deepcopy(base), copy.deepcopy(base)
    worker = upstream.Worker(theirs)
    engine = engine_over(upstream, ours, phase="zero", streams="shared", window=4, decay=0.9)
    sigma, alpha = 0.4, 0.05
    for step in range(7):  # longer than the window, so history eviction is covered
        worker.apply_quzo_perturb_update(coeffs_for(step), sigma, alpha, 0.9, 4)
        engine.update(coeffs_for(step), sigma, alpha, list(SHAPES))
        for name in SHAPES:
            assert torch.equal(theirs[name].qweight, ours[name].qweight), (step, name)
    assert not torch.equal(ours["a.mlp"].qweight, base["a.mlp"].qweight)


def test_upstream_gives_same_shape_layers_identical_noise(upstream):
    """In the original implementation, layers with the same shape and seed receive the same noise tensor."""
    theirs = packed_modules(SHAPES, fill=8)  # mid-range codes, so nothing is gated at the boundary
    worker = upstream.Worker(theirs)
    before = {n: worker._unpack_qweight(m.qweight, 4).clone() for n, m in theirs.items()}
    worker.perturb_self_weights(4242, 0.8)
    delta = {n: worker._unpack_qweight(m.qweight, 4) - before[n] for n, m in theirs.items()}
    assert int(delta["a.q_proj"].abs().sum()) > 0
    assert torch.equal(delta["a.q_proj"], delta["b.q_proj"])

    ours = packed_modules(SHAPES, fill=8)
    engine = engine_over(upstream, ours, streams="per_group")
    store = engine.store
    engine.perturb(4242, 0.8, list(SHAPES))
    assert not torch.equal(store.read("a.q_proj") - before["a.q_proj"], store.read("b.q_proj") - before["b.q_proj"])
