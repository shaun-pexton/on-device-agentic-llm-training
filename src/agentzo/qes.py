"""The on-device optimizer: QES with seed replay, restricted to chosen parameter groups.

QESEngine runs next to the weights (in the vLLM worker on a GPU, in-process for
the toy backend). It only ever sees integer codes through a CodeStore, so the
same code is exercised by the CPU tests and by the GPU backend.
"""
from __future__ import annotations

import functools
import json
import math
import time
from collections import deque
from statistics import NormalDist
from typing import Any, Protocol, Sequence

import numpy as np
import torch

from . import codes as C
from .program import ProgramError, compile_program, program_id

MAX_READ = 4096  # most codes one read or edit may touch
MAX_HISTORY_WINDOW = 512  # most weights whose per-weight optimizer statistics one call returns
_SIGN = {"+": 1, "-": -1, "0": 0}
MAX_SPANS = 16  # most [start, stop] spans in one channel selection
_FP_CHUNK = 1 << 20  # chunk size for computing the weight checksum
_FP_MOD = 2**61 - 1


class EngineBroken(RuntimeError):
    """An update failed part-way, so the weights match no journal record. Rebuild them by replay."""


class CodeStore(Protocol):
    """Named groups of integer codes; one group is one quantized weight tensor.

    `read` returns codes in the store's own ("native") order: Marlin's for the vLLM INT4 backend, [outputs, inputs]
    for the toy and mixed-bit backends; random noise is indifferent
    to it. Channel addressing goes through `shape`, `index` and `mask`, which work on the [outputs, inputs]
    matrix. A store without them, or that raises ValueError for a group, cannot be read, edited or searched
    by channel.
    """

    def names(self) -> list[str]: ...
    def bits(self, name: str) -> int: ...
    def read(self, name: str) -> torch.Tensor: ...
    def write(self, name: str, codes: torch.Tensor) -> None: ...
    def snapshot(self, name: str) -> Any: ...
    def load(self, name: str, snap: Any) -> None: ...
    # optional, for addressing by channel:
    #   shape(name) -> [outputs, inputs]
    #   index(name, rows, cols) -> LongTensor of native flat positions of that window, shaped like it
    #   mask(name, row_mask, col_mask) -> bool tensor of native shape (None selects every channel)
    #   scales(name) -> [outputs, groups] float tensor, or None


class DictStore:
    """CodeStore over a dict of integer tensors shaped [out, in]; native order is matrix order."""

    def __init__(self, tensors: dict[str, torch.Tensor], bits: int = 4):
        self.tensors = tensors
        self._bits = bits

    def names(self):
        return list(self.tensors)

    def shape(self, name):
        return list(self.tensors[name].shape)

    def index(self, name, rows, cols):
        t = self.tensors[name]
        return torch.arange(t.numel(), device=t.device).view(t.shape)[rows[0]:rows[1], cols[0]:cols[1]]

    def mask(self, name, row_mask, col_mask):
        t = self.tensors[name]
        out = torch.ones(t.shape, dtype=torch.bool, device=t.device)
        if row_mask is not None:
            out &= row_mask.to(t.device)[:, None]
        if col_mask is not None:
            out &= col_mask.to(t.device)[None, :]
        return out

    def bits(self, name):
        return self._bits

    def read(self, name):
        return self.tensors[name]

    def write(self, name, codes):
        self.tensors[name].copy_(codes)

    def snapshot(self, name):
        return self.tensors[name].clone()

    def load(self, name, snap):
        self.tensors[name].copy_(snap)


def _int(x, what: str) -> int:
    if isinstance(x, bool) or not isinstance(x, int):
        raise ValueError(f"{what} must be an integer, got {x!r}")
    return x


def _span(x, what: str) -> tuple[int, int]:
    if not isinstance(x, (list, tuple)) or len(x) != 2:
        raise ValueError(f"{what} must be [start, stop]")
    return _int(x[0], what), _int(x[1], what)


def _spans(x, what: str, size: int) -> list[list[int]]:
    """A list of [start, stop) spans within [0, size)."""
    if not isinstance(x, (list, tuple)) or not x or len(x) > MAX_SPANS:
        raise ValueError(f"{what} must be a list of 1 to {MAX_SPANS} [start, stop] spans")
    out = []
    for span in x:
        start, stop = _span(span, what)
        if not 0 <= start < stop <= size:
            raise ValueError(f"{what}: span {[start, stop]} is outside [0, {size}]")
        out.append([start, stop])
    return out


def _guarded(method):
    """Refuse every call once the engine is known to be inconsistent."""

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        if self._broken:
            raise EngineBroken(self._broken)
        return method(self, *args, **kwargs)

    return wrapper


class QESEngine:
    def __init__(self, store: CodeStore):
        self.store = store
        self.decay = 0.9
        self.streams = "shared"
        self.phase = "uniform"
        self.phase_seed = 0
        self.history: deque = deque(maxlen=50)
        self._perturbed: dict[str, Any] | None = None  # snapshots while a perturbation is applied
        self._txn: dict[str, Any] = {}  # snapshots of groups with uncommitted direct edits
        # The point back_to_mark() returns to: the optimizer history then, and a host-memory copy of each group
        # taken just before its first write after the mark.
        self._mark: dict | None = None
        self._broken: str | None = None
        self.programs: dict[str, dict] = {}  # agent-written programs by id, for their perturb() (see program.py)
        self.totals = {n: {"updates": 0, "changed": 0, "attempted": 0, "boundary_hits": 0} for n in store.names()}

    #### ---- setup ---- ####

    @_guarded
    def configure(self, *, window: int = 50, decay: float = 0.9, streams: str = "shared",
                  phase: str = "uniform", phase_seed: int = 0) -> None:
        if phase not in ("uniform", "zero"):
            raise ValueError(f"phase must be 'uniform' or 'zero', got {phase!r}")
        C.group_seed(1, "", streams)  # validates `streams`
        self.decay, self.streams, self.phase, self.phase_seed = float(decay), streams, phase, int(phase_seed)
        if window != self.history.maxlen:
            self.history = deque(self.history, maxlen=int(window))

    @_guarded
    def info(self) -> list[dict]:
        out = []
        for name in self.store.names():
            codes = self.store.read(name)
            out.append({"name": name, "shape": self._shape(name), "bits": self.store.bits(name),
                        "n_params": codes.numel()})
        return out

    def _shape(self, name: str) -> list[int]:
        """[outputs, inputs] where the store knows it; otherwise the shape it stores the codes in."""
        return list(self.store.shape(name)) if hasattr(self.store, "shape") else list(self.store.read(name).shape)

    #### ---- agent-written perturbations ---- ####

    @_guarded
    def load_program(self, source: str) -> dict:
        """Compile an agent-written program next to the weights, so its perturb() can draw noise.

        The engine caches compiled programs by a hash of their source. Loading the same source again reuses
        its compiled hooks."""
        pid = program_id(source)
        if pid not in self.programs:
            self.programs[pid] = compile_program(source)
        return {"id": pid, "hooks": sorted(self.programs[pid])}

    def _check_noise(self, noise: dict | None) -> None:
        if noise is None:
            return
        if not isinstance(noise, dict) or set(noise) - {"program", "params"} or "program" not in noise:
            raise ValueError("noise must be {program, params}")
        hooks = self.programs.get(noise["program"])
        if hooks is None:
            raise ValueError(f"noise: program {noise['program']!r} is not loaded here (load_program first)")
        if "perturb" not in hooks:
            raise ValueError("noise: the program defines no perturb()")
        if not isinstance(noise.get("params", {}), dict):
            raise ValueError("noise params must be an object")

    def _noise_fn(self, name: str, noise: dict | None, native_shape, cache: dict | None):
        """Noise function for C.stochastic_perturbation from the program's perturb(), or None.

        perturb() draws in [outputs, inputs] order, so rows and columns are channels whatever the kernel's
        order; the result is scattered into the store's order here. The position index this needs (8 bytes a
        weight on a repacked layout) is built where used and kept for one call at most."""
        if not noise:
            return None
        fn, params = self.programs[noise["program"]]["perturb"], noise.get("params") or {}
        logical, native_shape = self._shape(name), tuple(native_shape)
        numel = math.prod(native_shape)
        if math.prod(logical) != numel or tuple(logical) == native_shape or not hasattr(self.store, "index"):
            logical, positions = list(native_shape), None
        else:
            key = ("positions", name)
            if cache is not None and key in cache:
                positions = cache[key]
            else:
                positions = self.store.index(name, (0, logical[0]), (0, logical[1])).reshape(-1)
                if cache is not None:
                    cache[key] = positions

        def draw(shape, sigma, gen):
            out = fn(name, list(logical), sigma, gen, params)
            if not isinstance(out, torch.Tensor) or list(out.shape) != list(logical) or not out.is_floating_point():
                raise ProgramError(f"perturb({name!r}) must return a float tensor of shape {list(logical)}, got "
                                   + (f"{out.dtype} {list(out.shape)}" if isinstance(out, torch.Tensor)
                                      else type(out).__name__))
            out = out.to(device=gen.device, dtype=torch.float32)
            if not bool(torch.isfinite(out).all()):
                raise ProgramError(f"perturb({name!r}) returned values that are not finite")
            if positions is None:
                return out.reshape(native_shape)
            native = torch.empty(numel, dtype=torch.float32, device=out.device)
            native[positions.to(out.device)] = out.reshape(-1)
            return native.view(native_shape)

        return draw

    @_guarded
    @torch.no_grad()
    def check_noise(self, noise: dict, groups: Sequence[str], seed: int = 1, sigma: float = 0.01) -> dict:
        """Dry-run a program's perturb() on each group as the optimizer would call it.

        Checks that it is deterministic for a seed, the right shape and finite. Returns, per group, the time
        taken and the fraction of codes it would move."""
        self._check_noise(noise)
        self._check_groups(list(groups))
        out = {}
        for name in groups:
            codes = self.store.read(name).to(torch.int32)
            fn = self._noise_fn(name, noise, codes.shape, {})
            t0 = time.perf_counter()
            u = C.stochastic_perturbation(codes.shape, codes.device, seed, sigma, self.store.bits(name), fn)
            ms = (time.perf_counter() - t0) * 1e3
            again = C.stochastic_perturbation(codes.shape, codes.device, seed, sigma, self.store.bits(name), fn)
            if not torch.equal(u, again):
                raise ProgramError(f"perturb({name!r}) is not deterministic: the same seed gave different noise "
                                   "(draw every random number from `gen`)")
            out[name] = {"ms": round(ms, 2), "moved_frac": float((C.gate(codes, u, self.store.bits(name)) != 0)
                                                                .float().mean())}
        return out

    #### ---- per-group settings: sigma, alpha and a channel selection ---- ####

    def _settings(self, name: str, sigma: float, alpha: float, plan: dict | None) -> tuple[float, float, dict | None]:
        entry = (plan or {}).get(name) or {}
        focus = {k: entry[k] for k in ("rows", "cols") if entry.get(k) is not None} or None
        return float(entry.get("sigma", sigma)), float(entry.get("alpha", alpha)), focus

    def _check_plan(self, plan: dict | None) -> None:
        if plan is None:
            return
        if not isinstance(plan, dict):
            raise ValueError("plan must be an object {group: settings}")
        self._check_groups(list(plan))
        for name, entry in plan.items():
            if not isinstance(entry, dict) or set(entry) - {"sigma", "alpha", "rows", "cols"}:
                raise ValueError(f"plan for {name}: expected any of sigma, alpha, rows, cols")
            for key in ("sigma", "alpha"):
                if key in entry and not (isinstance(entry[key], (int, float)) and math.isfinite(entry[key])
                                         and entry[key] > 0):
                    raise ValueError(f"plan for {name}: {key} must be a positive number")
            if "rows" in entry or "cols" in entry:
                if not (hasattr(self.store, "mask") and hasattr(self.store, "shape")):
                    raise ValueError("this backend cannot address weights by channel")
                # Bounds only: masks are built where used and not kept, since a mask costs a byte per
                # weight, twice the 4-bit codes themselves.
                for key, size in zip(("rows", "cols"), self.store.shape(name)):
                    if entry.get(key) is not None:
                        _spans(entry[key], f"{name} {key}", size)

    def _mask(self, name: str, focus: dict | None, cache: dict | None) -> torch.Tensor | None:
        """Bool tensor of native shape selecting the focused channels, or None for the whole group."""
        if not focus:
            return None
        key = (name, json.dumps(focus, sort_keys=True))
        if cache is not None and key in cache:
            return cache[key]
        if not (hasattr(self.store, "mask") and hasattr(self.store, "shape")):
            raise ValueError("this backend cannot address weights by channel")
        out_size, in_size = self.store.shape(name)
        selected = []  # built on the CPU; the store moves them next to the weights
        for key_name, size in (("rows", out_size), ("cols", in_size)):
            spans = focus.get(key_name)
            if spans is None:
                selected.append(None)
                continue
            vec = torch.zeros(size, dtype=torch.bool)
            for start, stop in _spans(spans, f"{name} {key_name}", size):
                vec[start:stop] = True
            selected.append(vec)
        mask = self.store.mask(name, *selected)
        if cache is not None:
            cache[key] = mask
        return mask

    def _check_groups(self, names: Sequence[str]) -> None:
        if not isinstance(names, (list, tuple)) or not all(isinstance(n, str) for n in names):
            raise ValueError("parameter groups must be given as a list of names")
        unknown = [n for n in names if n not in self.totals]
        if unknown:
            raise ValueError(f"unknown parameter groups: {unknown[:5]}")
        if len(set(names)) != len(names):
            raise ValueError("a parameter group is listed twice")

    def _require_clean(self, what: str) -> None:
        if self._perturbed is not None:
            raise RuntimeError(f"{what} while a perturbation is applied; call restore() first")

    #### ---- population evaluation ---- ####

    @_guarded
    @torch.no_grad()
    def perturb(self, seed: int, sigma: float, active: Sequence[str], plan: dict | None = None,
                noise: dict | None = None) -> dict:
        """Apply the perturbation for `seed` to the active groups, keeping a copy to restore from.

        `plan` maps a group to its own `sigma` and/or a channel selection (`rows`, `cols`: lists of
        [start, stop) spans of the [outputs, inputs] matrix); groups not in it use `sigma` and every weight.
        The noise is drawn for the whole group and then masked, so a weight sees the same noise for a
        seed whatever the selection. `noise` ({program, params}) draws the noise with an agent-written perturb().
        """
        self._require_clean("perturb")
        self._check_groups(active)
        self._check_plan(plan)
        self._check_noise(noise)
        self._perturbed = {}
        changed = total = 0
        try:
            for name in active:
                bits = self.store.bits(name)
                sigma_g, _, focus = self._settings(name, sigma, 0.0, plan)
                codes = self.store.read(name).to(torch.int32)
                u = C.stochastic_perturbation(codes.shape, codes.device,
                                              C.group_seed(seed, name, self.streams), sigma_g, bits,
                                              self._noise_fn(name, noise, codes.shape, None))
                mask = self._mask(name, focus, None)
                if mask is not None:
                    u = u.masked_fill(~mask, 0)
                u = C.gate(codes, u, bits)
                self._perturbed[name] = self.store.snapshot(name)
                self.store.write(name, codes + u)
                changed += int((u != 0).sum())
                total += codes.numel()
        except BaseException:
            self.restore()
            raise
        return {"changed": changed, "n_params": total}

    def _direction_parts(self, windows) -> dict[str, list[tuple[torch.Tensor, Any]]]:
        """Parse an explicit direction into {group: [(flat positions, shift)]}.

        A direction is a list of windows {"group", "rows": [a, b], "cols": [a, b], "delta"}. Optional `signs`
        gives "+", "-" or "0" per weight of the window, row by row, multiplying delta: the shift becomes a
        tensor with one entry per position, and weights marked "0" are left out. The optimizer recomputes
        the positions on each call."""
        if not isinstance(windows, (list, tuple)) or not windows:
            raise ValueError("a direction is a non-empty list of windows")
        parts: dict[str, list] = {}
        for w in windows:
            if not isinstance(w, dict) or not {"group", "rows", "cols", "delta"} <= set(w) <= {
                    "group", "rows", "cols", "delta", "signs"}:
                raise ValueError("a direction window is {group, rows, cols, delta} plus optional signs")
            code_max = (1 << self.store.bits(w["group"])) - 1 if w["group"] in self.totals else 15
            shift = _int(w["delta"], "delta")
            if shift == 0 or abs(shift) > code_max:
                raise ValueError(f"delta must be a non-zero integer within +/-{code_max}")
            idx = self._window(w["group"], w["rows"], w["cols"])
            if "signs" in w:
                signs = w["signs"]
                if not isinstance(signs, str) or len(signs) != idx.numel() or set(signs) - set("+-0"):
                    raise ValueError(f"signs must be a string of {idx.numel()} characters +, - or 0 (one per "
                                     "weight of the window, row by row)")
                per = torch.tensor([_SIGN[ch] for ch in signs], dtype=torch.int32, device=idx.device)
                keep = per != 0
                if not bool(keep.any()):
                    raise ValueError("signs: every weight of the window is 0, so the direction moves nothing")
                idx, shift = idx.reshape(-1)[keep], per[keep] * shift
            parts.setdefault(w["group"], []).append((idx, shift))
        return parts

    def _direction_terms(self, directions) -> dict[str, list[tuple[torch.Tensor, int, float]]]:
        """{group: [(positions, shift, coeff)]} for an update.

        Each direction is a mirrored pair: it enters as +delta with its coefficient and -delta with the
        negated one, as a random pair does."""
        terms: dict[str, list] = {}
        for d in directions or ():
            if not isinstance(d, dict) or set(d) != {"windows", "coeff"}:
                raise ValueError("update directions are {windows, coeff}")
            coeff = float(d["coeff"])
            if not math.isfinite(coeff):
                raise ValueError("a direction's coefficient must be finite")
            for group, parts in self._direction_parts(d["windows"]).items():
                for idx, shift in parts:
                    terms.setdefault(group, []).extend([(idx, shift, coeff), (idx, -shift, -coeff)])
        return terms

    @_guarded
    @torch.no_grad()
    def perturb_direction(self, windows, sign: int = 1) -> dict:
        """Apply an explicit direction (see _direction_parts), negated for sign -1, keeping restore copies.

        Only the groups it touches are copied. A shift that would leave the code range is dropped, as for noise."""
        self._require_clean("perturb")
        if sign not in (1, -1):
            raise ValueError("sign must be 1 or -1")
        parts = self._direction_parts(windows)
        self._perturbed = {}
        changed = 0
        try:
            for name, group_parts in parts.items():
                code_max = (1 << self.store.bits(name)) - 1
                codes = self.store.read(name).to(torch.int32)
                flat = codes.reshape(-1)
                for idx, shift in group_parts:
                    old = flat[idx]
                    moved = old + sign * shift
                    new = torch.where((moved >= 0) & (moved <= code_max), moved, old)
                    flat[idx] = new
                    changed += int((new != old).sum())
                self._perturbed[name] = self.store.snapshot(name)
                self.store.write(name, codes)
        except BaseException:
            self.restore()
            raise
        return {"changed": changed}

    @_guarded
    @torch.no_grad()
    def restore(self) -> None:
        for name, snap in (self._perturbed or {}).items():
            self.store.load(name, snap)
        self._perturbed = None

    #### ---- update ---- ####

    def _initial_phase(self, name: str, codes: torch.Tensor) -> torch.Tensor:
        """Seeded random residual in [-0.5, 0.5) for the very first update of a run."""
        gen = torch.Generator(device=codes.device).manual_seed(C.group_seed(self.phase_seed + 1, name, "per_group"))
        return torch.rand(tuple(codes.shape), generator=gen, device=codes.device) - 0.5

    @_guarded
    @torch.no_grad()
    def update(self, coeffs: Sequence[Sequence], sigma: float, alpha: float, active: Sequence[str],
               plan: dict | None = None, directions: Sequence[dict] | None = None,
               noise: dict | None = None) -> dict:
        """One ES update of the active groups from per-seed coefficients.

        `plan` is as in perturb(), plus a per-group `alpha`. `directions` ([{windows, coeff}]) are explicit
        directions scored this step; they enter the estimate like the noise of a mirrored pair. Plan and
        directions are kept with the step so later steps replay them exactly."""
        self._require_clean("update")
        if self._txn:
            raise RuntimeError("update with uncommitted direct edits; call discard() or rollback() first")
        self._check_groups(active)
        self._check_plan(plan)
        self._check_noise(noise)
        for h in self.history:
            self._check_noise(h.get("noise"))  # every past step's program must still be here to replay it
        coeffs = [(int(s), float(c)) for s, c in coeffs]
        sigma, alpha = float(sigma), float(alpha)
        if not all(math.isfinite(v) for v in (sigma, alpha, *(c for _, c in coeffs))) or sigma <= 0:
            raise ValueError("update needs finite coefficients, a finite alpha and a positive finite sigma")
        directions = [{"windows": d["windows"], "coeff": float(d["coeff"])} for d in directions or ()] or None
        step_terms = self._direction_terms(directions)  # validated before any weight is written
        if set(step_terms) - set(active):
            raise ValueError(f"a direction touches a group that is not active: {sorted(set(step_terms) - set(active))}")

        # As in the original QES implementation, only the first update uses the random phase. A group that becomes
        # active later, or returns after its history left the window, starts from a zero residual, which is
        # what replay assumes at the start of a window anyway.
        use_phase = self.phase == "uniform" and len(self.history) == 0
        agg = {"changed": 0, "attempted": 0, "boundary_hits": 0, "n_params": 0}
        wrote = False
        masks: dict = {}  # built once per (group, selection) for this update and its replayed history
        try:
            for name in active:
                bits = self.store.bits(name)
                codes = self.store.read(name).to(torch.int32)

                def seed_fn(seed, name=name):
                    return C.group_seed(seed, name, self.streams)

                positions: dict = {}  # for agent-written noise; this group's only, so freed after it
                past = []
                for h in self.history:
                    if name in h["active"]:
                        s_h, a_h, f_h = self._settings(name, h["sigma"], h["alpha"], h.get("plan"))
                        past.append({"coeffs": h["coeffs"], "sigma": s_h, "alpha": a_h,
                                     "mask": self._mask(name, f_h, masks),
                                     "directions": self._direction_terms(h.get("directions")).get(name),
                                     "noise_fn": self._noise_fn(name, h.get("noise"), codes.shape, positions)})
                if past:
                    residual = C.replay_residual(codes, past, bits, self.decay, seed_fn)
                elif use_phase:
                    residual = self._initial_phase(name, codes)
                else:
                    residual = torch.zeros(codes.shape, dtype=torch.float32, device=codes.device)
                sigma_g, alpha_g, focus = self._settings(name, sigma, alpha, plan)
                mask = self._mask(name, focus, masks)
                if mask is not None and not past and use_phase:
                    residual.masked_fill_(~mask, 0.0)  # the first step's random phase moves only selected weights
                grad = C.grad_estimate(codes, coeffs, sigma_g, bits, seed_fn, mask, step_terms.get(name),
                                       self._noise_fn(name, noise, codes.shape, positions))
                float_step = grad.mul_(alpha_g).add_(residual, alpha=self.decay)
                new_codes, _, stats = C.discrete_step(codes, float_step, bits)
                self._keep_for_mark(name)
                self.store.write(name, new_codes)
                wrote = True

                totals = self.totals[name]
                totals["updates"] += 1
                for key, value in stats.items():
                    totals[key] += value
                    agg[key] += value
                agg["n_params"] += codes.numel()
        except BaseException as e:
            if wrote:
                # Making the update atomic would mean holding a second copy of every active group.
                # Instead the engine refuses to go on, and the journal (which has no record of this
                # step) remains the source of truth.
                self._broken = (f"an update failed part-way ({type(e).__name__}); some groups hold weights that "
                                "are in no journal record. Rebuild the model by replaying the journal onto the "
                                "base checkpoint.")
            raise
        self.history.append({"coeffs": coeffs, "sigma": sigma, "alpha": alpha, "active": frozenset(active),
                             "plan": plan or None, "directions": directions, "noise": noise or None})
        return {**agg, "mark_bytes": self.mark_bytes()}

    #### ---- save and restore weights and optimizer history ---- ####

    def _keep_for_mark(self, name: str) -> None:
        if self._mark is not None and name not in self._mark["copies"]:
            self._mark["copies"][name] = self.store.snapshot(name).to("cpu")

    @_guarded
    def mark(self) -> dict:
        """Set the point that back_to_mark() returns to, replacing any earlier one.

        Copies are lazy: each group is copied to host memory just before its first change after the mark, so the
        cost scales with the groups trained since, not with the model."""
        self._require_clean("mark")
        if self._txn:
            raise RuntimeError("mark with uncommitted direct edits")
        self._mark = {"history": list(self.history), "copies": {}}
        return {"mark_bytes": 0}

    @_guarded
    @torch.no_grad()
    def back_to_mark(self) -> dict:
        """Return the weights and the optimizer's history to the mark, which stays set."""
        self._require_clean("back_to_mark")
        if self._txn:
            raise RuntimeError("back_to_mark with uncommitted direct edits")
        if self._mark is None:
            raise ValueError("there is no mark to go back to")
        copies = self._mark["copies"]
        for name, snap in copies.items():
            self.store.load(name, snap)
        self.history = deque(self._mark["history"], maxlen=self.history.maxlen)
        self._mark["copies"] = {}
        return {"groups": len(copies)}

    def mark_bytes(self) -> int:
        """Host memory held by the mark's copies."""
        if self._mark is None:
            return 0
        return sum(t.numel() * t.element_size() for t in self._mark["copies"].values())

    #### ---- recent optimizer steps ---- ####

    def _history_sums(self, name: str):
        """Replay the window's steps that trained `name`, as update() does.

        Returns (sum of steps, sum of squared steps, pending residual, number of steps), where a step is
        alpha x the ES estimate in code units. Nothing is cached: the sums are rebuilt from the seeds each call."""
        bits = self.store.bits(name)
        codes = self.store.read(name).to(torch.int32)

        def seed_fn(seed):
            return C.group_seed(seed, name, self.streams)

        total = torch.zeros(codes.shape, dtype=torch.float32, device=codes.device)
        squares = torch.zeros_like(total)
        residual = torch.zeros_like(total)
        masks: dict = {}
        steps = 0
        for h in self.history:
            if name not in h["active"]:
                continue
            s_h, a_h, f_h = self._settings(name, h["sigma"], h["alpha"], h.get("plan"))
            step = C.grad_estimate(codes, h["coeffs"], s_h, bits, seed_fn, self._mask(name, f_h, masks),
                                   self._direction_terms(h.get("directions")).get(name),
                                   self._noise_fn(name, h.get("noise"), codes.shape, masks)).mul_(a_h)
            total.add_(step)
            squares.addcmul_(step, step)
            _, residual, _ = C.discrete_step(codes, step.add_(residual, alpha=self.decay), bits)
            steps += 1
        return total, squares, residual, steps

    @staticmethod
    def _consistency(total: torch.Tensor, squares: torch.Tensor) -> torch.Tensor:
        """Per weight, sum of steps / sqrt(sum of squared steps): how consistently the steps pushed it one way.

        Pure-noise steps (symmetric about zero) give mean 0 and variance 1; untouched weights give 0."""
        return total / squares.sqrt().clamp_min(1e-30)

    @_guarded
    @torch.no_grad()
    def history_stats(self, group: str, top: int = 8, rows: Sequence[int] | None = None,
                      cols: Sequence[int] | None = None) -> dict:
        """How consistently the window's steps pushed each weight of one group (`z`, see _consistency).

        Summarised for the group, per output and input channel, and per weight for an optional window. A
        channel's score is sum(z) / sqrt(n) over its n trained weights, so noise gives standard normal scores;
        `noise_max` is the largest score noise alone would typically give among that many channels."""
        self._require_clean("history_stats")
        self._check_groups([group])
        top = _int(top, "top")
        if not 1 <= top <= 32:
            raise ValueError("top must be between 1 and 32")
        window_idx = None
        if rows is not None or cols is not None:
            window_idx = self._window(group, rows, cols)
            if window_idx.numel() > MAX_HISTORY_WINDOW:
                raise ValueError(f"at most {MAX_HISTORY_WINDOW} weights per window for optimizer statistics")
        total, squares, residual, steps = self._history_sums(group)
        out: dict = {"group": group, "steps": steps, "window": self.history.maxlen, "decay": self.decay}
        if steps < 2:
            out["note"] = "fewer than 2 steps in the history window trained this group: nothing to add up"
            return out
        trained = squares > 0
        n_trained = int(trained.sum())
        # |residual| >= 0.4 code steps: close to moving (includes weights blocked at the end of the code range)
        out["pending_frac"] = float((residual.abs() >= 0.4).float().mean())
        z = self._consistency(total, squares)
        if window_idx is not None:
            flat = window_idx
            out["at"] = {"rows": list(rows), "cols": list(cols),
                         "z": [[round(v, 1) for v in r] for r in z.reshape(-1)[flat].tolist()],
                         "push": [[round(v, 2) for v in r] for r in total.reshape(-1)[flat].tolist()],
                         "pending": [[round(v, 2) for v in r] for r in residual.reshape(-1)[flat].tolist()]}
        del total, squares, residual
        out["trained_frac"] = n_trained / z.numel()
        if n_trained:
            zt = z[trained]
            out["z_abs_mean"] = round(float(zt.abs().mean()), 3)  # noise: 0.80
            out["z_over_2_frac"] = round(float((zt.abs() > 2).float().mean()), 4)  # noise: 0.046
        if hasattr(self.store, "index") and hasattr(self.store, "shape"):
            out.update(self._channel_scores(group, z, trained, top))
        return out

    def _channel_scores(self, name: str, z: torch.Tensor, trained: torch.Tensor, top: int) -> dict:
        """Top output and input channels by |sum(z) / sqrt(trained weights)|.

        Read in matrix order by row chunks, since a full index would cost 8 bytes per weight."""
        n_rows, n_cols = self.store.shape(name)
        zf, tf = z.reshape(-1), trained.reshape(-1)
        row_sum = torch.zeros(n_rows, dtype=torch.float64, device=z.device)
        row_n = torch.zeros_like(row_sum)
        col_sum = torch.zeros(n_cols, dtype=torch.float64, device=z.device)
        col_n = torch.zeros_like(col_sum)
        chunk = max(1, (1 << 20) // n_cols)
        for r0 in range(0, n_rows, chunk):
            r1 = min(n_rows, r0 + chunk)
            idx = self.store.index(name, (r0, r1), (0, n_cols)).to(z.device)
            zc, tc = zf[idx].double(), tf[idx].double()
            row_sum[r0:r1], row_n[r0:r1] = zc.sum(1), tc.sum(1)
            col_sum += zc.sum(0)
            col_n += tc.sum(0)
        out = {}
        for key, sums, counts in (("rows", row_sum, row_n), ("cols", col_sum, col_n)):
            score = sums / counts.clamp_min(1).sqrt()
            k = min(top, score.numel())
            best = torch.topk(score.abs(), k).indices.tolist()
            values = score.tolist()
            out[key] = {"top": [[i, round(values[i], 2)] for i in best],
                        "noise_max": round(NormalDist().inv_cdf(1 - 1 / (2 * score.numel())), 2)}
        return out

    #### ---- inspection and direct edits ---- ####

    @_guarded
    @torch.no_grad()
    def stats(self, names: Sequence[str]) -> list[dict]:
        """Per-group summary that does not depend on how the kernel orders the codes."""
        self._check_groups(names)
        out = []
        for name in names:
            bits = self.store.bits(name)
            codes = self.store.read(name)
            hist = torch.bincount(codes.reshape(-1).to(torch.int64), minlength=1 << bits)
            n = codes.numel()
            extra = self.store.extra_stats(name) if hasattr(self.store, "extra_stats") else {}
            out.append({"name": name, "shape": self._shape(name), "bits": bits, "n_params": n,
                        "code_hist": hist.tolist(),
                        "saturated_frac": float(hist[0] + hist[-1]) / n,
                        **self.totals[name], **extra})
        return out

    def _window(self, group: str, rows, cols) -> torch.Tensor:
        """Native flat positions of a [rows, cols] window of the [outputs, inputs] matrix."""
        if not hasattr(self.store, "index"):
            raise ValueError("this backend cannot address weights by channel")
        self._check_groups([group])
        shape = self._shape(group)
        (r0, r1), (c0, c1) = _span(rows, "rows"), _span(cols, "cols")
        if not (0 <= r0 < r1 <= shape[0] and 0 <= c0 < c1 <= shape[1]):
            raise ValueError(f"rows {list(rows)} / cols {list(cols)} outside {group} of shape {list(shape)}")
        if (r1 - r0) * (c1 - c0) > MAX_READ:
            raise ValueError(f"at most {MAX_READ} codes per call")
        return self.store.index(group, (r0, r1), (c0, c1))

    @_guarded
    @torch.no_grad()
    def read(self, group: str, rows: Sequence[int], cols: Sequence[int]) -> list[list[int]]:
        idx = self._window(group, rows, cols)
        return self.store.read(group).reshape(-1)[idx].tolist()

    @_guarded
    @torch.no_grad()
    def read_scales(self, group: str, rows: Sequence[int], cols: Sequence[int]) -> dict | None:
        """Quantization scales for a window's rows and the input groups its columns fall in.

        None if the store has no scales. A weight's value is (code - 2**(bits-1)) * scale for symmetric GPTQ."""
        self._window(group, rows, cols)  # validates
        scales = self.store.scales(group) if hasattr(self.store, "scales") else None
        if scales is None:
            return None
        n_inputs = self._shape(group)[1]
        size = n_inputs // scales.shape[1]
        (r0, r1), (c0, c1) = _span(rows, "rows"), _span(cols, "cols")
        g0, g1 = c0 // size, -(-c1 // size)
        return {"scales": [[float(f"{v:.4g}") for v in row] for row in scales[r0:r1, g0:g1].tolist()],
                "group_size": size, "first_group": g0, "zero_code": 1 << (self.store.bits(group) - 1)}

    @_guarded
    @torch.no_grad()
    def edit(self, group: str, rows: Sequence[int], cols: Sequence[int],
             values: list[list[int]] | None = None, delta: int | None = None) -> dict:
        """Overwrite a window of codes (`values`) or shift it (`delta`). Pending until discard()/rollback()."""
        self._require_clean("edit")
        if (values is None) == (delta is None):
            raise ValueError("pass exactly one of `values` or `delta`")
        idx = self._window(group, rows, cols)
        code_max = (1 << self.store.bits(group)) - 1
        codes = self.store.read(group).to(torch.int32)
        flat = codes.reshape(-1)
        old = flat[idx].clone()
        if values is None:
            if abs(_int(delta, "delta")) > code_max:
                raise ValueError(f"delta must be within +/-{code_max}")
            new = old + delta
        else:
            n_rows, n_cols = idx.shape
            if (not isinstance(values, list) or len(values) != n_rows
                    or any(not isinstance(row, list) or len(row) != n_cols for row in values)):
                raise ValueError(f"values must be {n_rows} row(s) of {n_cols} integer(s)")
            if any(not 0 <= _int(v, "values") <= code_max for row in values for v in row):
                raise ValueError(f"edit leaves the code range [0, {code_max}]")
            new = torch.tensor(values, dtype=torch.int32, device=codes.device)
        if int(new.min()) < 0 or int(new.max()) > code_max:
            raise ValueError(f"edit leaves the code range [0, {code_max}]")
        if group not in self._txn:
            self._txn[group] = self.store.snapshot(group)
        self._keep_for_mark(group)
        flat[idx] = new
        self.store.write(group, codes)
        return {"group": group, "rows": list(rows), "cols": list(cols), "values": new.tolist(),
                "changed": int((new != old).sum())}

    @_guarded
    @torch.no_grad()
    def rollback(self) -> int:
        """Undo every direct edit since the last discard()."""
        self._require_clean("rollback")
        n = len(self._txn)
        for name, snap in self._txn.items():
            self.store.load(name, snap)
        self._txn = {}
        return n

    @_guarded
    def discard(self) -> int:
        """Keep the direct edits made so far and drop their undo copies."""
        n = len(self._txn)
        self._txn = {}
        return n

    @_guarded
    @torch.no_grad()
    def fingerprint(self) -> int:
        """Checksum of every code, computed on the device in small chunks.

        It catches accidental divergence (a wrong base model, a missed or altered update); it is not a
        cryptographic hash.
        """
        total = 0
        for i, name in enumerate(self.store.names()):
            flat = self.store.read(name).reshape(-1)
            linear = quadratic = 0
            for start in range(0, flat.numel(), _FP_CHUNK):
                c = flat[start:start + _FP_CHUNK].to(torch.int64)
                idx = torch.arange(start, start + c.numel(), device=c.device, dtype=torch.int64)
                linear += int((c * (idx % 65521 + 1)).sum())
                quadratic += int((c * c * (idx % 65519 + 1)).sum())
            total = (total * 1_000_003 + (i + 1) * (linear % _FP_MOD) + 7919 * (quadratic % _FP_MOD)) % _FP_MOD
        return total


#### ---- seeds and update coefficients ---- ####


def pair_seeds(run_seed: int, iteration: int, population: int) -> list[int]:
    """Mirrored seeds for one iteration: [+s1, -s1, +s2, -s2, ...]."""
    if population < 2 or population % 2:
        raise ValueError(f"population must be even and >= 2, got {population}")
    if run_seed < 0:
        raise ValueError("the run seed must be >= 0")
    rng = np.random.default_rng([int(run_seed), int(iteration)])
    out: list[int] = []
    for s in rng.integers(1, 2**30, size=population // 2).tolist():
        out += [int(s), -int(s)]
    return out


def mirrored_coeffs(seeds: Sequence[int], fitness: dict[int, float], clip: float = 3.0,
                    shaping: str = "zscore") -> list[list]:
    """Per-seed coefficients from mirrored-pair fitness differences.

    "zscore" (original QES implementation): differences standardised, then clipped. "rank": differences replaced by their
    centred ranks (ties share a rank), scaled to unit spread, then clipped; insensitive to outliers and to
    the reward's scale. Either way, pairs that all score the same give zero coefficients.
    """
    if shaping == "zscore":
        return mirrored_zscore(seeds, fitness, clip)
    if shaping != "rank":
        raise ValueError(f"shaping must be 'zscore' or 'rank', got {shaping!r}")
    base = [s for s in seeds if s > 0]
    diffs = np.array([fitness[s] - fitness[-s] for s in base], dtype=np.float64)
    ranks = np.empty(len(diffs))
    ranks[np.argsort(diffs, kind="stable")] = np.arange(len(diffs), dtype=np.float64)
    for value in np.unique(diffs):  # ties share their mean rank
        ranks[diffs == value] = ranks[diffs == value].mean()
    centred = ranks - ranks.mean()
    z = np.clip(centred / (centred.std() + 1e-8), -clip, clip)
    by_seed = {s: float(c) for s, c in zip(base, z)}
    return [[int(s), by_seed[s] if s > 0 else -by_seed[-s]] for s in seeds]


def mirrored_zscore(seeds: Sequence[int], fitness: dict[int, float], clip: float = 3.0) -> list[list]:
    """Per-seed ES coefficients from mirrored-pair fitness differences, z-scored and clipped as in the original QES implementation.

    With a single pair the centred difference is always zero, so nothing is learned: use >= 2 pairs.
    """
    base = [s for s in seeds if s > 0]
    diffs = np.array([fitness[s] - fitness[-s] for s in base], dtype=np.float64)
    z = np.clip((diffs - diffs.mean()) / (diffs.std() + 1e-8), -clip, clip)
    by_seed = {s: float(c) for s, c in zip(base, z)}
    return [[int(s), by_seed[s] if s > 0 else -by_seed[-s]] for s in seeds]
