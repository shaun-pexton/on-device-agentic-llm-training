"""Integer-code math for QES-style forward-only training of quantized weights.

Each function works on unpacked codes, with one integer per weight. Codes range from 0 to 2**bits - 1
and are stored on the same device as the weights. Nothing here knows about model formats; backends hand
codes over through a CodeStore (qes.py).

With streams="shared" the arithmetic matches Xu et al.'s QES implementation (third_party/qes/utils_int4).
tests/test_upstream_parity.py checks the results against that code.
"""
from __future__ import annotations

import zlib
from typing import Callable, Iterable, Sequence

import torch

ROUND_SEED_OFFSET = 12345  # the original QES implementation seeds the rounding stream with seed + 12345


def split_seed(seed: int) -> tuple[int, int]:
    """(base, sign). A negative seed is the mirror image of its absolute value."""
    seed = int(seed)
    return (-seed, -1) if seed < 0 else (seed, 1)


def group_seed(seed: int, name: str, streams: str) -> int:
    """Seed used for one parameter group.

    "shared"    groups draw from the same stream, as in the original QES implementation. Groups of the same
                shape receive identical noise.
    "per_group" the group name is mixed in, so groups are perturbed independently.
    """
    if streams == "shared":
        return int(seed)
    if streams != "per_group":
        raise ValueError(f"streams must be 'shared' or 'per_group', got {streams!r}")
    base, sign = split_seed(seed)
    mixed = 1 + (base * 0x9E3779B1 + zlib.crc32(name.encode())) % (2**62 - 1)
    return sign * mixed


def stochastic_perturbation(shape: Sequence[int], device, seed: int, sigma: float, bits: int,
                            noise_fn: Callable | None = None) -> torch.Tensor:
    """Integer noise: sigma * N(0, 1), stochastically rounded, negated for mirror seeds.

    `noise_fn(shape, sigma, gen)`, agent-written (see program.py), replaces sigma * N(0, 1) with another real-valued
    perturbation drawn from the seeded generator `gen`. Rounding, mirroring and clamping are unchanged."""
    base, sign = split_seed(seed)
    gen_noise = torch.Generator(device=device).manual_seed(base)
    gen_round = torch.Generator(device=device).manual_seed(base + ROUND_SEED_OFFSET)
    if noise_fn is None:
        scaled = torch.randn(tuple(shape), generator=gen_noise, device=device) * float(sigma)
    else:
        scaled = noise_fn(tuple(shape), float(sigma), gen_noise)
    low = torch.floor(scaled)
    u = low + torch.bernoulli(scaled - low, generator=gen_round)
    if sign < 0:
        u = -u
    code_max = (1 << int(bits)) - 1
    return torch.clamp(u, min=-code_max, max=code_max).to(torch.int32)


def gate(codes: torch.Tensor, u: torch.Tensor, bits: int) -> torch.Tensor:
    """Zero the entries of `u` that would push a code outside [0, 2**bits - 1]."""
    candidate = codes + u
    out_of_range = (candidate < 0) | (candidate > (1 << int(bits)) - 1)
    return u.masked_fill(out_of_range, 0)


def grad_estimate(
    codes: torch.Tensor,
    coeffs: Iterable[tuple[int, float]],
    sigma: float,
    bits: int,
    seed_fn: Callable[[int], int],
    mask: torch.Tensor | None = None,
    directions: Sequence[tuple[torch.Tensor, int, float]] | None = None,
    noise_fn: Callable | None = None,
) -> torch.Tensor:
    """(1 / sigma) * sum_s coeff_s * gated_noise_s, regenerating each noise tensor from its seed.

    `mask` (bool, the codes' shape) keeps the noise only where True, as the perturbation did.
    `directions` are explicit perturbations, each (flat positions, shift, coeff); a shift is one integer, or an
    integer tensor with one per position. They are gated like the noise (a shift that would leave the code range
    contributes nothing) but not masked.
    """
    grad = torch.zeros(codes.shape, dtype=torch.float32, device=codes.device)
    for seed, coeff in coeffs:
        u = stochastic_perturbation(codes.shape, codes.device, seed_fn(seed), sigma, bits, noise_fn)
        if mask is not None:
            u = u.masked_fill(~mask, 0)
        grad.add_(gate(codes, u, bits).to(torch.float32), alpha=float(coeff))
    if directions:
        flat_grad, flat_codes = grad.view(-1), codes.reshape(-1)
        code_max = (1 << int(bits)) - 1
        for idx, shift, coeff in directions:
            idx = idx.reshape(-1).to(flat_codes.device)
            if isinstance(shift, torch.Tensor):
                shift = shift.reshape(-1).to(flat_codes.device)
                moved = flat_codes[idx] + shift
                ok = ((moved >= 0) & (moved <= code_max)).to(torch.float32)
                flat_grad.index_add_(0, idx, ok * shift.to(torch.float32) * float(coeff))
                continue
            moved = flat_codes[idx] + int(shift)
            ok = ((moved >= 0) & (moved <= code_max)).to(torch.float32)
            flat_grad.index_add_(0, idx, ok * (float(shift) * float(coeff)))
    return grad.mul_(1.0 / max(1e-8, float(sigma)))


def discrete_step(codes: torch.Tensor, float_step: torch.Tensor, bits: int):
    """Round a real-valued step onto the integer grid.

    Returns (new_codes, residual, stats). Moves that would leave the code range are dropped, and what could not
    be applied is carried in the residual.
    """
    delta = torch.round(float_step).to(torch.int32)
    moved = codes + delta
    valid = (moved >= 0) & (moved <= (1 << int(bits)) - 1)
    applied = torch.where(valid, delta, torch.zeros_like(delta))
    residual = (float_step - applied.to(torch.float32)).clamp_(-1.5, 1.5)
    stats = {
        "attempted": int((delta != 0).sum()),
        "boundary_hits": int((~valid & (delta != 0)).sum()),
        "changed": int((applied != 0).sum()),
    }
    return codes + applied, residual, stats


def replay_residual(
    codes: torch.Tensor,
    history: Iterable[dict],
    bits: int,
    decay: float,
    seed_fn: Callable[[int], int],
) -> torch.Tensor:
    """Rebuild the error-feedback residual by replaying past updates.

    This implementation and the original QES implementation both start from zero at the beginning of the window
    and approximate past codes with the current codes. The original uses the current alpha throughout. Here each
    past step uses its recorded sigma and alpha and, if present, its channel selection (`mask`), explicit
    directions and agent-written noise.
    """
    residual = torch.zeros(codes.shape, dtype=torch.float32, device=codes.device)
    for step in history:
        grad = grad_estimate(codes, step["coeffs"], step["sigma"], bits, seed_fn, step.get("mask"),
                             step.get("directions"), step.get("noise_fn"))
        float_step = grad.mul_(float(step["alpha"])).add_(residual, alpha=float(decay))
        _, residual, _ = discrete_step(codes, float_step, bits)
    return residual
