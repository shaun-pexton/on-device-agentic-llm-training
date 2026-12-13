"""The simulated phone.

A Runtime owns one quantized model (through a Backend), runs the local forward-only optimizer, counts every
forward evaluation by who asked for it, holds peak memory to a budget, and exposes five operations to the cloud
agent: inspect, configure, evaluate, commit, revert. Arguments and results are plain JSON, so the same surface
can be an LLM tool schema or an RPC to a real phone.

Only memory and evaluations are modelled. MobileSpec (Tan et al., 2026, arXiv:2611.04797) motivated our use
of a GPU for forward evaluations by showing that the same quantized model produced similar validation loss
on an iPhone and a GPU server.
"""
from __future__ import annotations

import atexit
import json
import math
import os
import socket
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, replace
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any, Protocol, Sequence

import numpy as np

from .journal import Journal, replay
from .program import ProgramError, Timer, call_host_hook, compile_program, json_value, program_id
from .qes import MAX_READ, MAX_SPANS, mirrored_coeffs, pair_seeds

GIB = 1024**3
OPS = ("inspect", "configure", "evaluate", "commit", "revert")
AGENT_TUNABLE = ("sigma", "alpha", "population", "active", "train_batch", "scale", "focus", "shaping", "coeff_clip",
                 "directions", "wake", "program")
# What an agent program's schedule() may set for one iteration (see program.py), plus "noise" for its perturb().
SCHEDULABLE = ("sigma", "alpha", "population", "active", "train_batch", "scale", "focus", "shaping", "coeff_clip")
MAX_COEFF = 10.0  # most a shape() coefficient may be, either way
PROGRAM_ERRORS_KEPT = 20
CONTEXT_TRAJECTORY = 50  # recent iterations a program's ctx holds
CONTEXT_KEYS = ("it", "reward_mean", "reward_std", "reward_max", "pop_accuracy", "sigma", "alpha", "population",
                "n_active", "train_batch", "changed_frac", "boundary_hit_frac", "evals_es")

# Sanity limits on optimizer settings, whoever sets them. 4-bit codes span 16 levels (3-bit 8, 6-bit 64). Xu et al. use
# alpha / sigma = 0.05 with a population of 50.
SIGMA_RANGE = (1e-6, 8.0)
POPULATION_RANGE = (4, 512)  # a single mirrored pair always z-scores to zero and learns nothing
MAX_ALPHA_OVER_SIGMA = 1.0
MULTIPLIER_RANGE = (1e-3, 1e3)  # per-group multipliers of sigma and alpha
CLIP_RANGE = (0.5, 10.0)
MAX_RULES = 32  # entries in `scale` or `focus`
SHAPINGS = ("zscore", "rank")
MAX_DIRECTIONS = 8  # explicit directions scored next to the random population
MAX_DIRECTION_WINDOWS = 4  # windows in one direction
MAX_DIRECTION_SHIFT = 4  # codes one direction may shift a weight by
MAX_SIGNED_WINDOW = 1024  # weights in a window with per-weight signs (each step's journal record carries them)
# Wake conditions: the agent asks for an early turn when a metric of the run crosses a threshold.
WAKE_METRICS = ("reward_mean", "reward_std", "reward_max", "pop_accuracy", "changed_frac", "boundary_hit_frac")
MAX_WAKE = 4
WAKE_FOR_RANGE = (1, 200)  # consecutive iterations the condition must hold
EVALUATIONS_SHOWN = 10  # past `evaluate` results listed by `inspect config`
CHANGES_SHOWN = 30  # latest committed changes listed by `inspect changes`
CHECKS_AFTER_SHOWN = 8  # latest validation checks listed after each change
CHANGE_WHY_CHARS = 300  # of each reason, in the change log
MAX_WHY = 1000  # characters of a call's reason kept in the journal (metrics.jsonl logs it in full)
DIRECTION_SEED = 2**31  # direction k scores under pseudo-seeds +/-(DIRECTION_SEED + k); pair_seeds stay below 2**30


class MemoryBudgetExceeded(RuntimeError):
    pass


@dataclass
class MemoryBudget:
    limit_bytes: int = 5 * GIB
    enforce: bool = True

    def exceeded(self, peak_bytes: int) -> bool:
        return self.enforce and peak_bytes > self.limit_bytes

    def check(self, peak_bytes: int, where: str) -> None:
        if self.exceeded(peak_bytes):
            raise MemoryBudgetExceeded(
                f"{where}: peak {peak_bytes / GIB:.3f} GiB exceeds the {self.limit_bytes / GIB:.3f} GiB budget")


class Backend(ABC):
    """One device holding one quantized model."""

    @abstractmethod
    def engine(self, method: str, **kwargs) -> Any:
        """Call a QESEngine method next to the weights."""

    @abstractmethod
    def run(self, inputs: list) -> tuple[list, int]:
        """One forward evaluation per input. Returns (outputs, tokens generated or 0)."""

    def loglik(self, requests: list) -> tuple[list, int]:
        """Score a target continuation per request, for tasks with mode = "loglik".

        Each output is {"logprob": mean log-probability per target token, "match": whether greedy
        decoding would produce the target}. Returns (outputs, tokens scored).
        """
        raise NotImplementedError(f"{type(self).__name__} cannot score likelihoods")

    @abstractmethod
    def memory(self) -> tuple[int, int]:
        """(current, peak) bytes in use on the device: what the memory budget limits."""

    def allocated(self) -> tuple[int, int] | None:
        """(current, peak) bytes of live tensors, or None where that equals memory().

        They differ when the allocator keeps free blocks reserved; the optimizer's footprint is taken from these."""
        return None

    def _allocated(self) -> tuple[int, int]:
        return self.allocated() or self.memory()

    def reset_peak(self) -> None:
        pass

    def device(self) -> str | None:
        """What the optimizer's random draws depend on, or None if unknown.

        Seeded CUDA noise is reproducible only on the same kind of device: torch's random kernels size their
        launch by the GPU's SM count, and two GPUs sold as the same model have reported different counts (128 and
        94 SMs on two A100s). A run can be replayed or resumed only where this string matches.
        """
        return None


def check_device(recorded: str | None, current: str | None, what: str) -> None:
    """Refuse to replay or resume a run on a device whose random draws differ from the one it ran on."""
    if recorded and current and recorded != current:
        raise ValueError(f"{what}: the run was made on [{recorded}], this device is [{current}]. The optimizer's "
                         "noise is drawn on the device and differs between them, so the journal cannot be "
                         "replayed here. Use a device of the same kind (CUDA_VISIBLE_DEVICES selects the GPU).")


class Task(Protocol):
    # Optional attribute `mode`: "generate" (default; Backend.run) or "loglik" (Backend.loglik).
    def examples(self, split: str) -> Sequence[Any]: ...  # "train", "val", "test"
    def to_input(self, example: Any) -> Any: ...
    def score(self, example: Any, output: Any) -> tuple[float, bool]: ...  # (finite reward, correct)
    def describe(self, example: Any, output: Any) -> dict: ...  # a failure example the agent may read


@dataclass(frozen=True)
class ESConfig:
    """Defaults match the original QES settings for Qwen2.5-1.5B INT4. Other models need their own."""

    # the agent may change these through `configure`
    sigma: float = 0.01
    alpha: float = 5e-4
    population: int = 50
    active: tuple[str, ...] = ("*",)  # glob patterns over parameter-group names
    train_batch: int | None = None  # train examples per population member; None = the whole split
    # The search, per group. Each is a list of rules; a group takes the first rule whose `match` (a glob)
    # fits its name, and groups no rule fits use the plain settings.
    #   scale  [{"match": glob, "sigma": x, "alpha": y}]  multiply sigma and/or alpha for those groups
    #   focus  [{"match": glob, "rows": [[a, b], ...], "cols": [[a, b], ...]}]  perturb and update only these
    #          output channels (rows) and/or input channels (cols) of those groups; [a, b) spans
    scale: tuple = ()
    focus: tuple = ()
    shaping: str = "zscore"  # how pair differences become coefficients: zscore (original QES implementation) or rank
    coeff_clip: float = 3.0
    #   directions  [{"windows": [{"group", "rows": [a, b], "cols": [a, b], "delta": k}, ...]}]  explicit
    #          perturbations: each is scored every iteration as one more mirrored pair (+d and -d, on the same
    #          batch as the population) and enters the update with its coefficient, shaped together with the population's pairs
    directions: tuple = ()
    # Conditions that trigger an agent turn before its scheduled time.
    #   [{"metric": one of WAKE_METRICS, "at_most" or "at_least": x, "for": n iterations in a row}]
    wake: tuple = ()
    # optimizer code the agent wrote (Python source; see program.py). None: plain QES with the settings above.
    program: str | None = None
    # fixed for the run
    decay: float = 0.9
    window: int = 50
    streams: str = "shared"
    phase: str = "uniform"


class Runtime:
    def __init__(self, backend: Backend, task: Task, cfg: ESConfig | None = None, *, seed: int = 0,
                 budget: MemoryBudget | None = None, run_dir: str | Path | None = None, overwrite: bool = False,
                 resume: bool = False, meta: dict | None = None, fp_every: int = 25,
                 max_evals: int | None = None):
        """
        max_evals  the run's evaluation budget, optimizer and agent together. `evaluate` is refused beyond it
                   and train() stops before a step that would exceed it, so no run overspends.
        resume     continue the run in `run_dir`: its journal is replayed onto `backend` (which must hold the
                   same base model), and its seed, settings and evaluation budget replace the arguments.
                   Pass `max_evals` to change the evaluation budget of the continued run.
        """
        self.backend, self.task = backend, task
        self.run_dir = Path(run_dir) if run_dir else None
        self._lock = _RunLock(self.run_dir) if self.run_dir else None  # one process per run directory
        try:
            self._start(cfg, seed, budget, overwrite, resume, meta, fp_every, max_evals)
        except BaseException:
            self.close()
            raise

    def _start(self, cfg, seed, budget, overwrite, resume, meta, fp_every, max_evals) -> None:
        backend = self.backend
        prior = described = None
        if resume:
            if not self.run_dir:
                raise ValueError("resume needs run_dir")
            prior = Journal.reopen(self.run_dir / "journal.jsonl")
            described = next((r for r in prior.records if r["k"] == "meta"), None)
            if described is None:
                raise ValueError(f"{self.run_dir}: the journal does not describe its run, so it cannot be resumed")
            check_device(described.get("device"), self.backend.device(), f"cannot resume {self.run_dir}")
            seed, cfg = described["seed"], ESConfig(**described["config"])
            recorded_budget = described.get("max_evals")
            for r in prior.records:
                if r["k"] == "config":  # settings the agent committed along the way
                    cfg = replace(cfg, **{k: r.get(k, getattr(cfg, k)) for k in AGENT_TUNABLE})
                elif r["k"] == "budget":
                    recorded_budget = r["max_evals"]
            max_evals = recorded_budget if max_evals is None else max_evals
        self.seed = _integer(seed, "seed", 0)
        self.budget = budget or MemoryBudget()
        self.fp_every = fp_every
        self.max_evals = None if max_evals is None else _integer(max_evals, "max_evals", 1)
        self.planned_iterations: int | None = None  # set by train(), shown to the agent
        self._report_cache: tuple | None = None
        groups = backend.engine("info")
        self.names: list[str] = [g["name"] for g in groups]
        self.shapes: dict[str, list[int]] = {g["name"]: g["shape"] for g in groups}
        self.it = 0
        self.evals = {"es": 0, "agent": 0, "report": 0}  # examples scored, by who asked
        self.tokens = {"es": 0, "agent": 0, "report": 0}
        self.agent_calls = self.agent_errors = self.budget_refusals = 0
        self.peak_bytes = 0
        self.trajectory: list[dict] = []
        self._failures: list[dict] = []
        # The model's own scores from `evaluate`, oldest first, and per split which problems the last one solved
        # ("0"/"1" per problem, in order). `evaluate` always takes the first n problems of a split, so two calls
        # compare problem by problem.
        self.evaluations: list[dict] = []
        self._solved: dict[str, tuple[int, str]] = {}
        self._eval_bits: str | None = None  # of the call being carried out, for its metrics row
        # The weights with the best validation score so far, kept by the engine as its mark:
        # {"it", "n", "accuracy", "solved"}. `revert` with to="best" returns to them.
        self.best: dict | None = None
        self._saved_cfg: ESConfig | None = None  # config before the open transaction
        # The agent's program (if any): compiled hooks by program id, the dict it keeps between calls (and the
        # program that dict belongs to), its recent errors, and this iteration's settings and batch as it chose them.
        self._compiled: dict[str, dict] = {}
        self._engine_programs: set[str] = set()  # programs the engine has compiled
        self._program_state: dict = {}
        self._state_text = "{}"
        self._state_pid: str | None = None
        self.program_errors: list[dict] = []
        self._step_cache: tuple | None = None
        self.last_step: dict | None = None
        # Per training problem: how the perturbed models have done on it ({seen, members, solved, r_sum, r_sq,
        # last_it, last_solved_frac, last_reward_sd}); rebuilt from the metrics on resume.
        self.problem_stats: list[dict] = [_new_problem() for _ in self.task.examples("train")]
        self._pending_edits: list[dict] = []
        self._pending_whys: list[str] = []  # reasons given for the pending settings changes
        self._why: str | None = None  # reason attached to the call being carried out
        self.turn_reason = "scheduled"  # why the agent is being consulted now; set by the training loop
        self.turn_interval: int | None = None  # evaluations between scheduled turns; set by the training loop
        # The last committed change to the settings or weights, or return to the best ({"it", "what"}), so the agent
        # can tell how long its current trial has run.
        self.last_change: dict | None = None
        self.cfg = self._validated(cfg or ESConfig())

        if prior is not None:
            # Agent turns and reports are scheduled in units of one iteration at the run's first settings.
            self.unit_evals = described.get("unit_evals") or self.step_evals()
            self._resume(prior, recorded_budget)
            return
        self.unit_evals = self.step_evals()

        # Nothing but run.lock is written before this point, so a rejected configuration cannot damage an existing run.
        self.journal = Journal(self.run_dir / "journal.jsonl" if self.run_dir else None, overwrite=overwrite)
        if self.run_dir:
            (self.run_dir / "metrics.jsonl").write_text("")

        engine_cfg = {"window": self.cfg.window, "decay": self.cfg.decay, "streams": self.cfg.streams,
                      "phase": self.cfg.phase, "phase_seed": self.seed}
        backend.engine("configure", **engine_cfg)
        self.base_bytes = backend.memory()[0]
        self.base_alloc = backend._allocated()[0]
        self.journal.append({"k": "meta", "seed": self.seed, "config": asdict(self.cfg), "n_groups": len(groups),
                             "n_params": sum(g["n_params"] for g in groups), "max_evals": self.max_evals,
                             "unit_evals": self.unit_evals, "memory_budget_bytes": self.budget.limit_bytes,
                             "memory_budget_enforced": self.budget.enforce, "device": backend.device(),
                             **(meta or {})})
        self.journal.append({"k": "engine", **engine_cfg})
        self._journal_fingerprint()  # of the base weights: replay onto a different model fails at once

    def _resume(self, journal: Journal, recorded_budget: int | None) -> None:
        """Rebuild the weights and the optimizer's history from the journal, and the counters from both logs."""
        self.journal = journal
        self.base_bytes = self.backend.memory()[0]
        self.base_alloc = self.backend._allocated()[0]
        self.it = replay(journal.records, self.backend.engine)["iterations"]  # checks each recorded weight checksum
        metrics = self.run_dir / "metrics.jsonl"
        text = metrics.read_text() if metrics.exists() else ""
        if text and not text.endswith("\n"):  # a crash cut the last line: keep it only if complete, as the journal does
            lines = text.splitlines()
            try:
                json.loads(lines[-1])
            except json.JSONDecodeError:
                lines = lines[:-1]
            text = "".join(line + "\n" for line in lines)
            tmp = metrics.with_suffix(".jsonl.tmp")
            tmp.write_text(text)
            os.replace(tmp, metrics)  # otherwise the next record would join the damaged line
        for line in text.splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue  # a line cut off by the crash
            if rec.get("kind") == "es" and rec["it"] < self.it:
                self.trajectory.append({k: v for k, v in rec.items() if k not in ("kind", "problems", "program")})
                probs = rec.get("problems")
                for j, i in enumerate(probs["i"] if probs else ()):
                    self._count_problem(i, rec["it"], rec["members"], probs["solved"][j], probs["r_sum"][j],
                                        probs["r_sq"][j])
                if "state" in (rec.get("program") or {}):
                    self._program_state = rec["program"]["state"]
                    self._state_text = self._state_logged = json.dumps(self._program_state, sort_keys=True)
                    self._state_pid = rec["program"]["id"]
            if rec.get("kind") == "program_error" and rec["it"] < self.it:
                self.program_errors = (self.program_errors + [{k: v for k, v in rec.items() if k != "kind"}])[
                    -PROGRAM_ERRORS_KEPT:]
            if rec.get("kind") in ("es", "agent"):
                for who in ("es", "agent"):
                    self.evals[who] = rec.get(f"evals_{who}", self.evals[who])
                    self.tokens[who] = rec.get(f"tokens_{who}", self.tokens[who])
                for name in ("agent_calls", "agent_errors", "budget_refusals"):
                    setattr(self, name, rec.get(name, getattr(self, name)))
            if rec.get("kind") == "agent" and rec.get("op") == "evaluate" and "solved" in rec and rec["it"] <= self.it:
                self._record_evaluation(rec["it"], rec["split"], rec["reward"], rec["solved"]).update(
                    {k: rec[k] for k in ("vs_best", "new_best") if k in rec})
        # Replay rebuilt the optimizer's saved mark. Read its validation score from the latest mark record.
        mark = next((r for r in reversed(journal.records) if r["k"] == "mark"), None)
        if mark is not None:
            self.best = {k: mark[k] for k in ("it", "n", "accuracy", "solved")}
        changed = next((r for r in reversed(journal.records) if r["k"] in ("config", "edit", "back")), None)
        if changed is not None:
            self.last_change = {"it": changed["it"], "what": {"config": "settings", "edit": "edit",
                                                              "back": "back to best"}[changed["k"]]}
        back = next((r for r in reversed(journal.records) if r["k"] in ("mark", "back")), None)
        if back is not None and back["k"] == "back":
            self._solved["val"] = (self.best["it"], self.best["solved"])
        # The journal is written before the metrics, so the optimizer's own counters are taken from it.
        last = next((r for r in reversed(journal.records) if r["k"] == "es" and "evals_es" in r), None)
        if last is not None:
            self.evals["es"], self.tokens["es"] = last["evals_es"], last["tokens_es"]
        self.journal.append({"k": "resume", "it": self.it})
        if self.max_evals != recorded_budget:
            self.journal.append({"k": "budget", "it": self.it, "max_evals": self.max_evals})
        self._write_metric("resume", {"it": self.it})

    def set_max_evals(self, max_evals: int | None) -> None:
        """Change the run's evaluation budget, and record the change."""
        max_evals = None if max_evals is None else _integer(max_evals, "max_evals", 1)
        if max_evals != self.max_evals:
            self.max_evals = max_evals
            self.journal.append({"k": "budget", "it": self.it, "max_evals": max_evals})

    def step_evals(self) -> int:
        """Evaluations the next ES step will cost at the current settings (as the agent's program sets them)."""
        step = self._step_plan()
        return (step["cfg"].population + 2 * len(step["cfg"].directions)) * len(step["indices"])

    def spent(self) -> int:
        """Evaluations charged to the run so far: the optimizer's and the agent's."""
        return self.evals["es"] + self.evals["agent"]

    def close(self) -> None:
        """Give up the run directory. finish() calls this; the lock is also released at interpreter exit."""
        if getattr(self, "_lock", None):
            self._lock.release()

    #### ---- helpers ---- ####

    def _resolve(self, patterns: Sequence[str]) -> list[str]:
        names = [n for n in self.names if any(fnmatchcase(n, p) for p in patterns)]
        if not names:
            raise ValueError(f"no parameter group matches {list(patterns)}")
        return names

    def _validated(self, cfg: ESConfig) -> ESConfig:
        sigma = _number(cfg.sigma, "sigma", *SIGMA_RANGE)
        alpha = _number(cfg.alpha, "alpha", 1e-12, MAX_ALPHA_OVER_SIGMA * sigma)
        cfg = replace(
            cfg, sigma=sigma, alpha=alpha, active=tuple(_patterns(cfg.active, "active")),
            population=_integer(cfg.population, "population", *POPULATION_RANGE),
            train_batch=None if cfg.train_batch is None else _integer(cfg.train_batch, "train_batch", 1))
        if cfg.population % 2:
            raise ValueError("population must be even (members are mirrored pairs)")
        self._resolve(cfg.active)
        if cfg.shaping not in SHAPINGS:
            raise ValueError(f"shaping must be one of {list(SHAPINGS)}, got {cfg.shaping!r}")
        if cfg.program is not None:
            self._hooks(cfg.program)  # compiles it, or raises
        cfg = replace(cfg, coeff_clip=_number(cfg.coeff_clip, "coeff_clip", *CLIP_RANGE),
                      scale=self._scale_rules(cfg.scale), focus=self._focus_rules(cfg.focus),
                      directions=self._direction_rules(cfg.directions, self._resolve(cfg.active)),
                      wake=self._wake_rules(cfg.wake))
        for name in self.names:  # every group's own settings must be valid, not only the plain ones
            sigma_g, alpha_g = self._group_sigma_alpha(name, cfg)
            if not SIGMA_RANGE[0] <= sigma_g <= SIGMA_RANGE[1]:
                raise ValueError(f"scale: sigma of {name} would be {sigma_g:g}, outside {list(SIGMA_RANGE)}")
            if alpha_g > MAX_ALPHA_OVER_SIGMA * sigma_g:
                raise ValueError(f"scale: alpha of {name} would exceed its sigma ({alpha_g:g} > {sigma_g:g})")
        return cfg

    def _rules(self, rules, what: str, keys: tuple[str, ...]) -> list[dict]:
        if isinstance(rules, dict):
            rules = [rules]
        if not isinstance(rules, (list, tuple)) or len(rules) > MAX_RULES:
            raise ValueError(f"{what} must be a list of at most {MAX_RULES} rules")
        out = []
        for rule in rules:
            if not isinstance(rule, dict) or not isinstance(rule.get("match"), str):
                raise ValueError(f'{what}: every rule is an object with "match" (a glob over group names)')
            _only(rule, ("match",) + keys, f"{what} rule")
            self._resolve([rule["match"]])  # must match something
            out.append(rule)
        return out

    def _scale_rules(self, rules) -> tuple:
        out = []
        for rule in self._rules(rules, "scale", ("sigma", "alpha")):
            if "sigma" not in rule and "alpha" not in rule:
                raise ValueError("scale: a rule needs `sigma` and/or `alpha` (multipliers)")
            out.append({"match": rule["match"], **{k: _number(rule[k], f"scale {k}", *MULTIPLIER_RANGE)
                                                   for k in ("sigma", "alpha") if k in rule}})
        return tuple(out)

    def _focus_rules(self, rules) -> tuple:
        out = []
        for rule in self._rules(rules, "focus", ("rows", "cols")):
            if rule.get("rows") is None and rule.get("cols") is None:
                raise ValueError("focus: a rule needs `rows` and/or `cols`, lists of [start, stop] spans")
            clean = {"match": rule["match"]}
            for key, axis in (("rows", 0), ("cols", 1)):
                if rule.get(key) is None:
                    continue
                spans = rule[key]
                if not isinstance(spans, (list, tuple)) or not spans or len(spans) > MAX_SPANS:
                    raise ValueError(f"focus {key}: a list of 1 to {MAX_SPANS} [start, stop] spans")
                clean[key] = [[_integer(a, f"focus {key}", 0), _integer(b, f"focus {key}", 1)] for a, b in
                              (_pair(span, f"focus {key}") for span in spans)]
                for name in self._resolve([rule["match"]]):
                    size = self.shapes[name][axis]
                    for a, b in clean[key]:
                        if not a < b <= size:
                            raise ValueError(f"focus {key}: span {[a, b]} is outside {name}, which has {size} "
                                             f"{'output' if axis == 0 else 'input'} channels")
            out.append(clean)
        return tuple(out)

    def _direction_rules(self, directions, active: Sequence[str]) -> tuple:
        if isinstance(directions, dict):
            directions = [directions]
        if not isinstance(directions, (list, tuple)) or len(directions) > MAX_DIRECTIONS:
            raise ValueError(f"directions must be a list of at most {MAX_DIRECTIONS} directions")
        out = []
        for d in directions:
            if not isinstance(d, dict) or not isinstance(d.get("windows"), (list, tuple)):
                raise ValueError('directions: every direction is an object {"windows": [...]}')
            _only(d, ("windows",), "direction")
            if not 1 <= len(d["windows"]) <= MAX_DIRECTION_WINDOWS:
                raise ValueError(f"directions: a direction has 1 to {MAX_DIRECTION_WINDOWS} windows")
            windows = []
            for w in d["windows"]:
                if not isinstance(w, dict):
                    raise ValueError("directions: a window is {group, rows, cols, delta}")
                _only(w, ("group", "rows", "cols", "delta", "signs"), "direction window")
                group = w.get("group")
                if group not in self.shapes:
                    raise ValueError(f"directions: unknown group {group!r}")
                if group not in active:
                    raise ValueError(f"directions: {group} is not active; a direction can only move active groups "
                                     "(pass directions: [] to clear them when changing `active`)")
                delta = _integer(w.get("delta"), "direction delta", -MAX_DIRECTION_SHIFT, MAX_DIRECTION_SHIFT)
                if delta == 0:
                    raise ValueError("directions: delta must be non-zero")
                (r0, r1), (c0, c1) = (_pair(w.get(k), f"direction {k}") for k in ("rows", "cols"))
                rows, cols = self.shapes[group]
                if not (0 <= r0 < r1 <= rows and 0 <= c0 < c1 <= cols):
                    raise ValueError(f"directions: window rows {[r0, r1]} / cols {[c0, c1]} is outside {group} "
                                     f"of shape {[rows, cols]}")
                if (r1 - r0) * (c1 - c0) > MAX_READ:
                    raise ValueError(f"directions: a window holds at most {MAX_READ} weights")
                window = {"group": group, "rows": [int(r0), int(r1)], "cols": [int(c0), int(c1)], "delta": delta}
                if "signs" in w:
                    n = (r1 - r0) * (c1 - c0)
                    if n > MAX_SIGNED_WINDOW:
                        raise ValueError(f"directions: a window with `signs` holds at most {MAX_SIGNED_WINDOW} weights")
                    signs = w["signs"]
                    if not isinstance(signs, str) or len(signs) != n or set(signs) - set("+-0") or not signs.strip("0"):
                        raise ValueError(f"directions: signs is a string of {n} characters +, - or 0 (row by row), "
                                         "not all 0")
                    window["signs"] = signs
                windows.append(window)
            out.append({"windows": windows})
        return tuple(out)

    @staticmethod
    def _wake_rules(rules) -> tuple:
        if isinstance(rules, dict):
            rules = [rules]
        if not isinstance(rules, (list, tuple)) or len(rules) > MAX_WAKE:
            raise ValueError(f"wake must be a list of at most {MAX_WAKE} conditions")
        out = []
        for rule in rules:
            if not isinstance(rule, dict):
                raise ValueError('wake: a condition is {"metric", "at_most" or "at_least", "for"}')
            _only(rule, ("metric", "at_most", "at_least", "for"), "wake condition")
            if rule.get("metric") not in WAKE_METRICS:
                raise ValueError(f"wake: metric must be one of {list(WAKE_METRICS)}")
            bounds = [k for k in ("at_most", "at_least") if k in rule]
            if len(bounds) != 1:
                raise ValueError("wake: give exactly one of `at_most` or `at_least`")
            out.append({"metric": rule["metric"], bounds[0]: _number(rule[bounds[0]], f"wake {bounds[0]}", -1e9, 1e9),
                        "for": _integer(rule.get("for", 1), "wake for", *WAKE_FOR_RANGE)})
        return tuple(out)

    def wake_check(self, since_it: int) -> str | None:
        """Describe the first wake condition held for its `for` iterations in a row, else the reason the
        program's wake() gives, else None.

        Only iterations from `since_it` on (normally the agent's last turn) count for the conditions."""
        recent = [r for r in self.trajectory if r["it"] >= since_it]
        for rule in self.cfg.wake:
            n, metric = rule["for"], rule["metric"]
            if len(recent) < n:
                continue
            if "at_most" in rule and all(r[metric] <= rule["at_most"] for r in recent[-n:]):
                return f"{metric} <= {rule['at_most']:g} for {n} iteration(s)"
            if "at_least" in rule and all(r[metric] >= rule["at_least"] for r in recent[-n:]):
                return f"{metric} >= {rule['at_least']:g} for {n} iteration(s)"
        return self._program_wake()

    @staticmethod
    def _first(rules, name: str) -> dict | None:
        return next((r for r in rules if fnmatchcase(name, r["match"])), None)

    def _group_sigma_alpha(self, name: str, cfg: ESConfig) -> tuple[float, float]:
        rule = self._first(cfg.scale, name) or {}
        return cfg.sigma * rule.get("sigma", 1.0), cfg.alpha * rule.get("alpha", 1.0)

    def plan(self, active: Sequence[str], cfg: ESConfig | None = None) -> dict:
        """Return optimizer settings for active groups with a scale or focus rule."""
        cfg = cfg or self.cfg
        out = {}
        for name in active:
            entry = {}
            if self._first(cfg.scale, name):
                entry["sigma"], entry["alpha"] = self._group_sigma_alpha(name, cfg)
            focus = self._first(cfg.focus, name)
            if focus:
                entry.update({k: focus[k] for k in ("rows", "cols") if k in focus})
            if entry:
                out[name] = entry
        return out

    def _score(self, examples: Sequence[Any], source: str):
        inputs = [self.task.to_input(e) for e in examples]
        if getattr(self.task, "mode", "generate") == "loglik":
            outputs, n_tokens = self.backend.loglik(inputs)
        else:
            outputs, n_tokens = self.backend.run(inputs)
        scored = [self.task.score(e, o) for e, o in zip(examples, outputs)]
        self.evals[source] += len(examples)
        self.tokens[source] += int(n_tokens)
        return [r for r, _ in scored], [ok for _, ok in scored], outputs

    def _train_indices(self, iteration: int, n: int | None) -> list[int]:
        """The default batch: n problems drawn for the iteration (all of them for None), in order."""
        n_train = len(self.task.examples("train"))
        if n is None or n >= n_train:
            return list(range(n_train))
        idx = np.random.default_rng([self.seed, iteration, 1]).choice(n_train, size=n, replace=False)
        return sorted(idx.tolist())

    #### ---- the agent's program ---- ####

    def _hooks(self, source: str | None) -> dict:
        if source is None:
            return {}
        pid = program_id(source)
        if pid not in self._compiled:
            try:
                self._compiled[pid] = compile_program(source)
            except ProgramError as e:
                raise ValueError(str(e)) from None
        return self._compiled[pid]

    @property
    def wake_hooked(self) -> bool:
        return "wake" in self._hooks(self.cfg.program)

    def _program_error(self, hook: str, e: BaseException) -> dict:
        err = {"it": self.it, "hook": hook, "error": f"{type(e).__name__}: {e}"[:500]}
        self.program_errors = (self.program_errors + [err])[-PROGRAM_ERRORS_KEPT:]
        self._write_metric("program_error", err)
        return err

    def problem_view(self) -> list[dict]:
        """Each training problem, its task features, and how the perturbed models have done on it."""
        features = getattr(self.task, "features", None)
        out = []
        for i, (example, s) in enumerate(zip(self.task.examples("train"), self.problem_stats)):
            row = {"i": i, **(features(example) if features else {}), "seen": s["seen"]}
            if s["members"]:
                mean = s["r_sum"] / s["members"]
                row.update(solved_frac=s["solved"] / s["members"], reward_mean=mean,
                           reward_sd=math.sqrt(max(0.0, s["r_sq"] / s["members"] - mean * mean)),
                           last_it=s["last_it"], last_solved_frac=s["last_solved_frac"],
                           last_reward_sd=s["last_reward_sd"])
            out.append(row)
        return out

    def program_context(self, cfg: ESConfig | None = None) -> dict:
        """Build a fresh context for the agent program. The `state` dictionary persists between calls."""
        cfg = cfg or self.cfg
        settings = {k: getattr(cfg, k) for k in AGENT_TUNABLE if k not in ("program", "wake")}
        return {
            "iteration": self.it, "evals_spent": self.spent(), "max_evals": self.max_evals,
            "turn_interval_evals": self.turn_interval, "seed": self.seed,
            "settings": json_value(_brief_directions(settings), "settings", 10**6),
            "groups": [{"name": n, "shape": list(self.shapes[n])} for n in self.names],
            "recent": [{k: r[k] for k in CONTEXT_KEYS if k in r} for r in self.trajectory[-CONTEXT_TRAJECTORY:]],
            "problems": self.problem_view(),
            "validation": [{k: e.get(k) for k in ("it", "n", "accuracy", "gained", "lost")}
                           for e in self.evaluations if e["split"] == "val"][-20:],
            "best": None if self.best is None else {k: self.best[k] for k in ("it", "n", "accuracy")},
            "rng": np.random.default_rng([self.seed, self.it, 7]),
            "state": self._program_state,
        }

    def _keep_state(self) -> None:
        """Check the program's state is plain JSON of bounded size; otherwise put back the last good one."""
        try:
            self._state_text = json.dumps(json_value(self._program_state, "ctx['state']"), sort_keys=True)
        except ProgramError as e:
            self._program_error("state", e)
            self._program_state = json.loads(self._state_text)

    def _schedule(self, hooks: dict, ctx: dict, cfg: ESConfig) -> tuple[ESConfig, dict | None, dict | None]:
        """(this iteration's settings, the program's noise params, what schedule() returned)."""
        if "schedule" not in hooks:
            return cfg, None, None
        out = call_host_hook(hooks["schedule"], ctx)
        if out is None:
            return cfg, None, None
        if not isinstance(out, dict):
            raise ProgramError("schedule() must return a dict (or None)")
        out = json_value(out, "schedule()")
        unknown = sorted(set(out) - set(SCHEDULABLE) - {"noise"})
        if unknown:
            raise ProgramError(f"schedule(): unknown setting(s) {unknown}; allowed: {list(SCHEDULABLE)} and noise")
        noise = out.get("noise")
        if noise is not None and not isinstance(noise, dict):
            raise ProgramError("schedule(): `noise` must be a dict (handed to perturb() as params)")
        settings = {k: v for k, v in out.items() if k != "noise"}
        if "active" in settings and isinstance(settings["active"], list):
            settings["active"] = tuple(settings["active"])
        try:
            return self._validated(replace(cfg, **settings)), noise, out
        except ValueError as e:
            raise ProgramError(f"schedule(): {e}") from None

    def _select(self, hooks: dict, ctx: dict, default: list[int]) -> list[int]:
        if "select" not in hooks:
            return default
        out = call_host_hook(hooks["select"], ctx)
        if out is None:
            return default
        n_train = len(self.task.examples("train"))
        out = json_value(out, "select()", 10**6)
        if not isinstance(out, list) or not out or not all(isinstance(i, int) and not isinstance(i, bool) for i in out):
            raise ProgramError("select() must return a non-empty list of training-problem indices (ints)")
        if len(set(out)) != len(out) or min(out) < 0 or max(out) >= n_train:
            raise ProgramError(f"select(): indices must be distinct and in [0, {n_train})")
        return out

    def _step_plan(self) -> dict:
        """This iteration's settings, batch and noise: the committed settings as the program adjusts them.

        Cached per iteration and settings, because the training loop asks for the step's cost before running it."""
        key = (self.it, id(self.cfg))
        if self._step_cache is not None and self._step_cache[0] == key:
            return self._step_cache[1]
        cfg, hooks = self.cfg, self._hooks(self.cfg.program)
        pid = program_id(cfg.program) if cfg.program else None
        if pid != self._state_pid:  # a new program starts with an empty state
            self._program_state, self._state_text, self._state_pid = {}, "{}", pid
        step = {"cfg": cfg, "indices": None, "noise": None, "errors": [], "schedule": None, "ctx": None}
        if hooks:
            ctx = step["ctx"] = self.program_context(cfg)
            try:
                step["cfg"], params, step["schedule"] = self._schedule(hooks, ctx, cfg)
            except Exception as e:  # the step goes on with the committed settings; the agent hears of it
                step["errors"].append(self._program_error("schedule", e))
                params = None
            if "perturb" in hooks:
                if pid not in self._engine_programs:  # compiled next to the weights once; idempotent
                    self.backend.engine("load_program", source=cfg.program)
                    self._engine_programs.add(pid)
                step["noise"] = {"program": pid, "params": params or {}}
        default = self._train_indices(self.it, step["cfg"].train_batch)
        try:
            step["indices"] = self._select(hooks, step["ctx"], default) if hooks else default
        except Exception as e:
            step["errors"].append(self._program_error("select", e))
            step["indices"] = default
        if hooks:
            self._keep_state()
        self._step_cache = (key, step)
        return step

    def _program_brief(self) -> dict | None:
        """The committed program in a few lines (`inspect program` has its source and state)."""
        source = self.cfg.program
        if source is None:
            return None
        return {"id": program_id(source), "hooks": sorted(self._hooks(source)), "chars": len(source),
                "state_chars": len(self._state_text), "errors": self.program_errors[-5:],
                "last_step": self.last_step}

    def _count_problem(self, i: int, it: int, members: int, solved: float, r_sum: float, r_sq: float) -> None:
        s = self.problem_stats[i]
        s["seen"] += 1
        s["members"] += members
        s["solved"] += int(solved)
        s["r_sum"] += float(r_sum)
        s["r_sq"] += float(r_sq)
        mean = r_sum / members
        s.update(last_it=it, last_solved_frac=solved / members,
                 last_reward_sd=math.sqrt(max(0.0, r_sq / members - mean * mean)))

    def _shaped(self, hooks: dict, ctx: dict, member_seeds: list[int], fitness: dict) -> dict | None:
        """Coefficients per member seed from the program's shape(), or None to use the configured shaping."""
        if "shape" not in hooks:
            return None
        base = [s for s in member_seeds if s > 0]
        diffs = [fitness[s] - fitness[-s] for s in base]
        out = json_value(call_host_hook(hooks["shape"], diffs, ctx), "shape()", 10**6)
        if (not isinstance(out, list) or len(out) != len(base)
                or not all(isinstance(c, (int, float)) and math.isfinite(c) for c in out)):
            raise ProgramError(f"shape() must return {len(base)} finite numbers, one per mirrored pair")
        by_seed = {s: max(-MAX_COEFF, min(MAX_COEFF, float(c))) for s, c in zip(base, out)}
        return {s: by_seed[s] if s > 0 else -by_seed[-s] for s in member_seeds}

    def _program_wake(self) -> str | None:
        hooks = self._hooks(self.cfg.program)
        if "wake" not in hooks:
            return None
        try:
            out = call_host_hook(hooks["wake"], self.program_context())
            self._keep_state()
        except Exception as e:
            self._program_error("wake", e)
            return None
        return f"program: {str(out)[:200]}" if out else None

    def _dry_run(self, cfg: ESConfig) -> dict:
        """Run a new program's hooks once as the next iteration would, and report what they chose and cost.

        Raises ValueError, keeping nothing, if any hook fails."""
        hooks = self._hooks(cfg.program)
        pid = program_id(cfg.program)
        saved_state, self._program_state = self._program_state, {}
        try:
            ctx = self.program_context(cfg)
            timer = Timer()
            step_cfg, params, chosen = self._schedule(hooks, ctx, cfg)
            indices = self._select(hooks, ctx, self._train_indices(self.it, step_cfg.train_batch))
            if "shape" in hooks:
                rng = np.random.default_rng(0)
                seeds = pair_seeds(self.seed, self.it, step_cfg.population)
                self._shaped(hooks, ctx, seeds, {s: float(rng.random()) for s in seeds})
            if "wake" in hooks:
                call_host_hook(hooks["wake"], ctx)
            json_value(self._program_state, "ctx['state']")
            report = {"id": pid, "hooks": sorted(hooks), "host_ms": round(timer.ms, 1),
                      "next_iteration": {"settings": chosen, "problems": len(indices),
                                         "evaluations": (step_cfg.population + 2 * len(step_cfg.directions))
                                         * len(indices)}}
            if "perturb" in hooks:
                self.backend.engine("load_program", source=cfg.program)
                active = self._resolve(step_cfg.active)
                check = self.backend.engine("check_noise", noise={"program": pid, "params": params or {}},
                                            groups=active, sigma=step_cfg.sigma)
                per_member = sum(c["ms"] for c in check.values())
                report["perturb"] = {"ms_per_member": round(per_member, 1),
                                     "moved_frac": {n: round(c["moved_frac"], 6) for n, c in list(check.items())[:8]},
                                     # the update regenerates every member's noise for each step in its window
                                     "update_replay_ms": round(per_member * step_cfg.population * self.cfg.window, 0)}
            return report
        except Exception as e:
            raise ValueError(f"program: {type(e).__name__}: {e}") from None
        finally:
            self._program_state = saved_state

    def _read_peak(self) -> int:
        _, peak = self.backend.memory()
        self.peak_bytes = max(self.peak_bytes, peak)
        return peak

    def _journal_fingerprint(self) -> None:
        self.journal.append({"k": "fp", "it": self.it, "value": self.backend.engine("fingerprint")})

    @property
    def has_pending(self) -> bool:
        return bool(self._pending_edits) or self._saved_cfg is not None

    #### ---- the local optimizer ---- ####

    def es_step(self) -> dict:
        """One QES iteration: score every population member, then update the active groups."""
        if self.has_pending:
            raise RuntimeError("uncommitted agent changes: commit or revert before the next ES step")
        it = self.it
        t_start, tokens_before = time.perf_counter(), self.tokens["es"]
        step = self._step_plan()
        cfg, indices, noise, errors = step["cfg"], step["indices"], step["noise"], list(step["errors"])
        hooks = self._hooks(self.cfg.program)
        active = self._resolve(cfg.active)
        train = self.task.examples("train")
        batch = [train[i] for i in indices]
        seeds = pair_seeds(self.seed, it, cfg.population)
        plan = self.plan(active, cfg) or None
        self.backend.reset_peak()

        # Explicit directions are scored as further mirrored pairs under pseudo-seeds, on the same batch.
        members = [(s, None) for s in seeds]
        for k, d in enumerate(cfg.directions):
            members += [(DIRECTION_SEED + k, (d, 1)), (-(DIRECTION_SEED + k), (d, -1))]
        while True:
            fitness: dict[int, float] = {}
            n_correct = 0
            perturb_s = score_s = 0.0
            solved = np.zeros(len(batch))  # per problem of the batch: members that solved it, rewards' sum and squares
            r_sum, r_sq = np.zeros(len(batch)), np.zeros(len(batch))
            try:
                for seed, direction in members:
                    t0 = time.perf_counter()
                    if direction is None:
                        self.backend.engine("perturb", seed=seed, sigma=cfg.sigma, active=active, plan=plan,
                                            **({"noise": noise} if noise else {}))
                    else:
                        self.backend.engine("perturb_direction", windows=direction[0]["windows"], sign=direction[1])
                    t1 = time.perf_counter()
                    try:
                        rewards, correct, _ = self._score(batch, "es")
                    finally:
                        t2 = time.perf_counter()
                        self.backend.engine("restore")
                    perturb_s += (t1 - t0) + (time.perf_counter() - t2)
                    score_s += t2 - t1
                    fitness[seed] = float(np.mean(rewards))
                    n_correct += sum(correct)
                    solved += np.asarray(correct, dtype=float)
                    r_sum += np.asarray(rewards, dtype=float)
                    r_sq += np.asarray(rewards, dtype=float) ** 2
                break
            except Exception as e:  # the program's perturb() failed: score the iteration again with the plain noise
                if noise is None:
                    raise
                errors.append(self._program_error("perturb", e))
                noise = None
        t_scored = time.perf_counter()

        # Everything is restored at this point, so stopping here leaves the weights and the journal untouched.
        bad = [s for s, f in fitness.items() if not math.isfinite(f)]
        if bad:
            raise RuntimeError(f"iteration {it}: non-finite fitness for seed {bad[0]}; rewards must be finite")
        self.budget.check(self._read_peak(), f"ES step {it} (scoring)")

        joint = None
        if "shape" in hooks:
            try:
                joint = self._shaped(hooks, step["ctx"], [s for s, _ in members], fitness)
            except Exception as e:
                errors.append(self._program_error("shape", e))
        if joint is None and cfg.directions:  # standardised together with the random pairs, then split off
            joint = dict(mirrored_coeffs([s for s, _ in members], fitness, cfg.coeff_clip, cfg.shaping))
        if joint is not None:
            coeffs = [[s, joint[s]] for s in seeds]
            directions = [{"windows": d["windows"], "coeff": joint[DIRECTION_SEED + k]}
                          for k, d in enumerate(cfg.directions)] or None
        else:
            coeffs, directions = mirrored_coeffs(seeds, fitness, cfg.coeff_clip, cfg.shaping), None
        if hooks:
            self._keep_state()
        update = self.backend.engine("update", coeffs=coeffs, sigma=cfg.sigma, alpha=cfg.alpha, active=active,
                                     plan=plan, **({"directions": directions} if directions else {}),
                                     **({"noise": noise} if noise else {}))
        t_updated = time.perf_counter()
        peak = self._read_peak()  # measure optimizer memory before computing the weight checksum
        peak_alloc = self.backend._allocated()[1]

        self.journal.append({"k": "es", "it": it, "coeffs": coeffs, "sigma": cfg.sigma, "alpha": cfg.alpha,
                             "active": active, **({"plan": plan} if plan else {}),
                             **({"directions": directions} if directions else {}),
                             **({"noise": noise} if noise else {}),
                             "evals_es": self.evals["es"], "tokens_es": self.tokens["es"]})
        self.it += 1
        self._report_cache = None
        if self.fp_every and self.it % self.fp_every == 0:
            self._journal_fingerprint()

        n_members = len(members)
        for j, i in enumerate(indices):
            self._count_problem(i, it, n_members, solved[j], r_sum[j], r_sq[j])
        values = list(fitness.values())
        record = {
            "it": it,
            # reward and accuracy of the perturbed population on the training batch, not of the current model
            "reward_mean": float(np.mean(values)), "reward_std": float(np.std(values)),
            "reward_max": float(np.max(values)),
            "pop_accuracy": n_correct / (len(members) * len(batch)),
            "sigma": cfg.sigma, "alpha": cfg.alpha, "population": cfg.population, "n_active": len(active),
            "n_planned": len(plan or {}),
            # weight assigned to each explicit direction in the optimizer update
            "direction_coeffs": [round(d["coeff"], 3) for d in directions or ()],
            "train_batch": len(batch),
            "changed_frac": update["changed"] / max(1, update["n_params"]),
            "boundary_hit_frac": update["boundary_hits"] / max(1, update["attempted"]),
            "evals_es": self.evals["es"], "evals_agent": self.evals["agent"],
            "tokens_es": self.tokens["es"], "tokens_agent": self.tokens["agent"],
            "agent_calls": self.agent_calls, "agent_errors": self.agent_errors,
            "budget_refusals": self.budget_refusals,
            # forward passes; applying and undoing perturbations; the update, which replays past seeds
            "score_s": score_s, "perturb_s": perturb_s, "update_s": t_updated - t_scored,
            # peak reserved (what the budget limits); reserved and allocated above the loaded model. The
            # optimizer's own footprint is over_base_alloc_gib: a reserved pool with free blocks hides it.
            "peak_gib": peak / GIB, "over_base_gib": (peak - self.base_bytes) / GIB,
            "over_base_alloc_gib": (peak_alloc - self.base_alloc) / GIB,
            # host copies the best-validation mark holds of groups trained since it (on a phone: flash storage)
            "mark_mib": update.get("mark_bytes", 0) / 2**20,
            # Tokens per evaluation in this optimizer step (generated, or scored for likelihood tasks such as LaMP).
            "tokens_per_eval": (self.tokens["es"] - tokens_before) / max(1, n_members * len(batch)),
            "members": n_members, "iteration_s": time.perf_counter() - t_start,
            # per problem of the batch (training-set index): members that solved it, sum and sum of squares of reward
            "problems": {"i": indices, "solved": solved.astype(int).tolist(), "r_sum": r_sum.tolist(),
                         "r_sq": r_sq.tolist()},
        }
        if hooks or noise:
            record["program"] = {"id": program_id(self.cfg.program), "noise": bool(noise),
                                 **({"schedule": step["schedule"]} if step["schedule"] else {}),
                                 **({"errors": errors} if errors else {})}
            if self._state_text != getattr(self, "_state_logged", None):
                record["program"]["state"] = json.loads(self._state_text)
                self._state_logged = self._state_text
        self.last_step = {"it": it, "settings": {k: getattr(cfg, k) for k in SCHEDULABLE}, "problems": len(indices),
                          "evaluations": n_members * len(batch), "noise": noise, "errors": errors}
        self.trajectory.append({k: v for k, v in record.items() if k not in ("problems", "program")})
        self._write_metric("es", record)
        # The step is fully recorded, so the weights and the journal agree even if this raises.
        self.budget.check(peak, f"ES step {it} (update)")
        return record

    #### ---- the five operations ---- ####

    def call(self, op: str, args: dict | None = None) -> dict:
        """The agent's entry point. A bad request comes back as {"ok": False, "error": ...} and leaves the weights
        and settings unchanged; it is still counted and logged. A call that exceeds the memory budget also
        discards all pending changes.

        The optional `why` field records the caller's reason. The runtime logs it with the call and includes
        it in the journal for committed settings, edits and returns to the best weights.
        """
        why = None
        if isinstance(args, dict) and "why" in args:
            args = dict(args)
            why = args.pop("why")
        if why is not None and not isinstance(why, str):
            result = {"ok": False, "error": "`why` must be a string"}
        else:
            self._why = (why or "").strip()[:MAX_WHY] or None
            try:
                result = self._call(op, args)
            finally:
                self._why = None
        bits, self._eval_bits = self._eval_bits, None
        self.agent_calls += 1
        self.agent_errors += not result["ok"]
        kept = ("error", "split", "n", "reward", "accuracy", "gained", "lost", "vs_best", "new_best", "committed",
                "reverted", "to")
        self._write_metric("agent", {"it": self.it, "op": op, "args": args,
                                     **({"why": why} if why is not None else {}), "ok": result["ok"],
                                     **{k: result[k] for k in kept if k in result},
                                     **({"solved": bits} if bits is not None and result["ok"] else {}),
                                     "evals_es": self.evals["es"], "evals_agent": self.evals["agent"],
                                     "tokens_es": self.tokens["es"], "tokens_agent": self.tokens["agent"],
                                     "agent_calls": self.agent_calls, "agent_errors": self.agent_errors,
                                     "budget_refusals": self.budget_refusals})
        return result

    def _call(self, op: str, args) -> dict:
        if op not in OPS:
            return {"ok": False, "error": f"unknown operation {op!r}; available: {list(OPS)}"}
        if args is None:
            args = {}
        if not isinstance(args, dict):
            return {"ok": False, "error": "arguments must be a JSON object"}
        self.backend.reset_peak()
        try:
            result = getattr(self, f"_op_{op}")(dict(args))
            self.budget.check(self._read_peak(), f"agent {op}")
        except ValueError as e:
            return {"ok": False, "error": str(e)}
        except MemoryBudgetExceeded as e:
            self._revert_pending()
            self.budget_refusals += 1
            return {"ok": False, "error": f"{e}; pending changes were reverted"}
        return {"ok": True, **result}

    def _op_inspect(self, args: dict) -> dict:
        what = args.pop("what", "groups")
        if what == "groups":
            _only(args, ("match",), "inspect groups")
            return {"groups": self.backend.engine("stats", names=self._resolve(_patterns(args.get("match", "*"),
                                                                                         "match")))}
        if what == "codes":
            window = _window_args(args, (), "inspect codes")
            return {"codes": self.backend.engine("read", **window),
                    **(self.backend.engine("read_scales", **window) or {})}
        if what == "optimizer":
            _only(args, ("group", "rows", "cols", "top"), "inspect optimizer")
            if not isinstance(args.get("group"), str) or args["group"] not in self.shapes:
                raise ValueError("inspect optimizer: `group` must name one parameter group")
            if ("rows" in args) != ("cols" in args):
                raise ValueError("inspect optimizer: give both rows and cols for a window, or neither")
            return {"optimizer": self.backend.engine(
                "history_stats", group=args["group"], top=_integer(args.get("top", 8), "top", 1, 32),
                **({"rows": list(_pair(args["rows"], "rows")), "cols": list(_pair(args["cols"], "cols"))}
                   if "rows" in args else {}))}
        if what == "run":
            _only(args, (), "inspect run")
            return {"run": self.run_facts()}
        if what == "changes":
            _only(args, (), "inspect changes")
            log = self.change_log()
            return {"changes": log[-CHANGES_SHOWN:], "earlier_changes": max(0, len(log) - CHANGES_SHOWN)}
        if what == "trajectory":
            _only(args, ("last",), "inspect trajectory")
            return {"trajectory": self.trajectory[-_integer(args.get("last", 20), "last", 1, 200):]}
        if what == "problems":
            _only(args, ("order", "n"), "inspect problems")
            order = args.get("order", "index")
            keys = {"index": None, "solved_frac": "solved_frac", "reward_sd": "last_reward_sd", "seen": "seen"}
            if order not in keys:
                raise ValueError(f"inspect problems: order must be one of {list(keys)}")
            rows = self.problem_view()
            if keys[order]:
                rows.sort(key=lambda r: (r.get(keys[order]) is None, -(r.get(keys[order]) or 0)))
            n = _integer(args.get("n", 50), "n", 1, len(rows))
            return {"problems": rows[:n], "of": len(rows), "summary": _problem_summary(rows)}
        if what == "program":
            _only(args, (), "inspect program")
            source = self.cfg.program
            return {"program": None if source is None else {
                "id": program_id(source), "hooks": sorted(self._hooks(source)), "source": source,
                "state": self._program_state, "errors": self.program_errors[-10:], "last_step": self.last_step}}
        if what == "failures":
            _only(args, ("n",), "inspect failures")
            return {"failures": self._failures[: _integer(args.get("n", 5), "n", 1, 20)]}
        if what == "config":
            _only(args, (), "inspect config")
            return {"config": {k: getattr(self.cfg, k) for k in AGENT_TUNABLE}, "iteration": self.it,
                    "planned_iterations": self.planned_iterations, "max_evals": self.max_evals,
                    "evals": dict(self.evals), "peak_gib": self.peak_bytes / GIB,
                    "budget_gib": self.budget.limit_bytes / GIB, "pending": self.has_pending,
                    "turn_reason": self.turn_reason, "turn_interval_evals": self.turn_interval,
                    "last_change": self.last_change, "train_problems": len(self.task.examples("train")),
                    "val_problems": len(self.task.examples("val")),
                    "evaluations": self.evaluations[-EVALUATIONS_SHOWN:],
                    "best": None if self.best is None else {k: self.best[k] for k in ("it", "n", "accuracy")},
                    "program": self._program_brief(), "problems_summary": _problem_summary(self.problem_view()),
                    "hours": round(sum(map(step_seconds, self.trajectory)) / 3600, 3),
                    **({"optimizer_gib": self.trajectory[-1]["over_base_alloc_gib"],
                        "best_copy_mib": self.trajectory[-1].get("mark_mib", 0.0)}
                       if self.trajectory and "over_base_alloc_gib" in self.trajectory[-1] else {})}
        raise ValueError(f"inspect: unknown target {what!r}; use groups, codes, optimizer, trajectory, failures, "
                         "problems, program, config, changes or run")

    def _op_configure(self, args: dict) -> dict:
        _only(args, ("optimizer", "edit"), "configure")
        optimizer, edit = args.get("optimizer"), args.get("edit")
        if optimizer is None and edit is None:
            raise ValueError("configure: pass `optimizer` (settings to change) and/or `edit` (codes to write)")
        new_cfg = None
        if optimizer is not None:
            if not isinstance(optimizer, dict):
                raise ValueError("configure: `optimizer` must be an object")
            _only(optimizer, AGENT_TUNABLE, "configure optimizer")
            new_cfg = self._validated(replace(self.cfg, **optimizer))
            dry_run = self._dry_run(new_cfg) if new_cfg.program and new_cfg.program != self.cfg.program else None
        # Nothing has been applied yet, so a rejected edit leaves the request without effect.
        if edit is not None:
            if not isinstance(edit, dict):
                raise ValueError("configure: `edit` must be an object")
            written = self.backend.engine("edit", **_window_args(edit, ("values", "delta"), "configure edit"))
            self._pending_edits.append({**written, **({"why": self._why} if self._why else {})})
        if new_cfg is not None:
            if self._saved_cfg is None:
                self._saved_cfg = self.cfg
            self.cfg = new_cfg
            if self._why:
                self._pending_whys.append(self._why)
        return {"pending": True, **({"program": dry_run} if new_cfg is not None and dry_run else {})}

    def _op_evaluate(self, args: dict) -> dict:
        _only(args, ("split", "n"), "evaluate")
        split = args.get("split", "val")
        if split not in ("train", "val"):
            raise ValueError("evaluate: split must be 'train' or 'val' (test is held out from the agent)")
        examples = list(self.task.examples(split))[: _integer(args.get("n", 64), "n", 1)]
        if self.max_evals is not None and self.spent() + len(examples) > self.max_evals:
            raise ValueError(f"evaluate: {len(examples)} evaluations requested, but only "
                             f"{max(0, self.max_evals - self.spent())} are left in the run's budget")
        rewards, correct, outputs = self._score(examples, "agent")
        self._report_cache = None
        self._failures = [self.task.describe(e, o) for e, o, ok in zip(examples, outputs, correct) if not ok][:20]
        self._eval_bits = "".join("1" if ok else "0" for ok in correct)
        record = self._record_evaluation(self.it, split, float(np.mean(rewards)), self._eval_bits)
        if split == "val":
            self._maybe_mark(record, self._eval_bits)
        return {k: v for k, v in record.items() if k != "it"}

    def run_facts(self) -> dict:
        """What is fixed about the run: model, task, budgets, and the settings it started from.

        The starting settings are the comparison: plain QES as configured before any agent change."""
        meta = next((r for r in self.journal.records if r["k"] == "meta"), {})
        start = meta.get("config", {})
        n_train = len(self.task.examples("train"))
        per_member = min(start.get("train_batch") or n_train, n_train)
        return {"task": meta.get("task"), "model": meta.get("model"), "groups": len(self.names),
                "weights": meta.get("n_params"), "train_problems": n_train,
                "val_problems": len(self.task.examples("val")), "evaluation_budget": self.max_evals,
                "memory_budget_gib": round(self.budget.limit_bytes / GIB, 2), "turn_interval_evals": self.turn_interval,
                "comparison": {"active": list(start.get("active") or ["*"]), "population": start.get("population"),
                               "sigma": start.get("sigma"), "alpha": start.get("alpha"), "train_batch": per_member,
                               "evals_per_iteration": (start.get("population") or 0) * per_member}}

    def change_log(self) -> list[dict]:
        """Every committed change of the run, oldest first: settings, edits and returns to best.

        Settings entries list only what changed. Each entry has its reason, the last validation score before it
        and the checks until the next change. Built from the journal and the validation history, so a resumed run
        has it whole."""
        def plain(x):
            return json.loads(json.dumps(x, default=str))

        meta = next((r for r in self.journal.records if r["k"] == "meta"), None)
        before = plain({k: (meta or {}).get("config", {}).get(k) for k in AGENT_TUNABLE})
        log = []
        for r in self.journal.records:
            if r["k"] == "config":
                now = plain({k: r.get(k, before.get(k)) for k in AGENT_TUNABLE})
                entry = {"it": r["it"], "what": "settings",
                         "set": _brief_directions({k: now[k] for k in AGENT_TUNABLE if now[k] != before.get(k)})}
                before = now
                whys = r.get("why") or []
            elif r["k"] == "edit":
                entry = {"it": r["it"], "what": "edit", "group": r["group"], "rows": r["rows"], "cols": r["cols"]}
                whys = [r["why"]] if r.get("why") else []
            elif r["k"] == "back":
                entry = {"it": r["it"], "what": "back to best", "to_it": r["to_it"]}
                whys = [r["why"]] if r.get("why") else []
            else:
                continue
            if whys:
                entry["why"] = " / ".join(w[:CHANGE_WHY_CHARS] for w in whys)
            log.append(entry)
        checks = [e for e in self.evaluations if e["split"] == "val"]
        for i, entry in enumerate(log):
            # A turn's check comes before the changes the turn commits, so a check at a change's own iteration
            # belongs to the change before it.
            until = log[i + 1]["it"] if i + 1 < len(log) else math.inf
            prior = [e for e in checks if e["it"] <= entry["it"]]
            after = [e for e in checks if entry["it"] < e["it"] <= until]
            if prior:
                entry["val_before"] = round(prior[-1]["accuracy"], 3)
            entry["val_after"] = [[e["it"], round(e["accuracy"], 3)] for e in after[-CHECKS_AFTER_SHOWN:]]
            if len(after) > CHECKS_AFTER_SHOWN:
                entry["checks_after"] = len(after)
        return log

    def _record_evaluation(self, it: int, split: str, reward: float, solved: str) -> dict:
        """Add an `evaluate` result to the history, with the problems it gained and lost against the previous
        one on the same split (over the problems both scored)."""
        record = {"it": it, "split": split, "n": len(solved), "reward": reward,
                  "accuracy": solved.count("1") / max(1, len(solved))}
        if split in self._solved:
            since, before = self._solved[split]
            pairs = list(zip(before, solved))
            record.update(since_it=since, compared=len(pairs), gained=pairs.count(("0", "1")),
                          lost=pairs.count(("1", "0")))
        self._solved[split] = (it, solved)
        self.evaluations.append(record)
        return record

    def _op_commit(self, args: dict) -> dict:
        _only(args, (), "commit")
        changed_cfg = self._saved_cfg is not None and self._saved_cfg != self.cfg
        if changed_cfg:
            self.journal.append({"k": "config", "it": self.it, **{k: getattr(self.cfg, k) for k in AGENT_TUNABLE},
                                 **({"why": self._pending_whys} if self._pending_whys else {})})
        for e in self._pending_edits:
            self.journal.append({"k": "edit", "it": self.it, "group": e["group"], "rows": e["rows"],
                                 "cols": e["cols"], "values": e["values"], **({"why": e["why"]} if "why" in e else {})})
        self.backend.engine("discard")
        self._report_cache = None
        if changed_cfg or self._pending_edits:
            self.last_change = {"it": self.it, "what": "settings" if changed_cfg else "edit"}
        result = {"committed": {"optimizer": changed_cfg, "edits": len(self._pending_edits)}}
        self._saved_cfg, self._pending_edits, self._pending_whys = None, [], []
        return result

    def _op_revert(self, args: dict) -> dict:
        _only(args, ("to",), "revert")
        to = args.get("to")
        if to is None:
            return {"reverted": self._revert_pending()}
        if to != "best":
            raise ValueError("revert: `to` must be \"best\" (the weights with the best validation score so far), "
                             "or left out to discard pending changes")
        if self.best is None:
            raise ValueError("revert to best: there is no validation score yet; evaluate on val first")
        reverted = self._revert_pending()
        restored = self.backend.engine("back_to_mark")["groups"]
        self.journal.append({"k": "back", "it": self.it, "to_it": self.best["it"],
                             **({"why": self._why} if self._why else {})})
        self._journal_fingerprint()
        self._report_cache = None
        self._solved["val"] = (self.best["it"], self.best["solved"])  # the weights are the best's again
        self.last_change = {"it": self.it, "what": "back to best"}
        return {"reverted": reverted, "to": {k: self.best[k] for k in ("it", "n", "accuracy")},
                "groups_restored": restored}

    def _maybe_mark(self, record: dict, solved: str) -> None:
        """Mark the weights for `revert to best` if this validation score is the best so far.

        Scores are compared only on the same problems (the first check's n). Pending edits are never marked."""
        best = self.best
        if best is not None and best["n"] == record["n"]:
            pairs = list(zip(best["solved"], solved))
            record["vs_best"] = {"it": best["it"], "accuracy": best["accuracy"],
                                 "gained": pairs.count(("0", "1")), "lost": pairs.count(("1", "0"))}
        if self._pending_edits or (best is not None and (best["n"] != record["n"]
                                                         or record["accuracy"] <= best["accuracy"])):
            record["new_best"] = False
            return
        self.backend.engine("mark")
        self.journal.append({"k": "mark", "it": self.it, "split": "val", "n": record["n"],
                             "accuracy": record["accuracy"], "solved": solved})
        self.best = {"it": self.it, "n": record["n"], "accuracy": record["accuracy"], "solved": solved}
        record["new_best"] = True

    def _revert_pending(self) -> dict:
        self.backend.engine("rollback")
        reverted = {"optimizer": self._saved_cfg is not None, "edits": len(self._pending_edits)}
        if self._saved_cfg is not None:
            self.cfg = self._saved_cfg
        self._saved_cfg, self._pending_edits, self._pending_whys = None, [], []
        return reverted

    def end_agent_turn(self) -> bool:
        """Discard anything the agent left uncommitted. Returns True if there was something to discard."""
        if not self.has_pending:
            return False
        self._revert_pending()
        return True

    #### ---- reporting ---- ####

    def report(self, split: str = "test", n: int | None = None, fresh: bool = False) -> dict:
        """Measure the current model.

        Asking again before the runtime changes anything returns the same record. Pass fresh=True if the weights
        were changed some other way (a replay, for instance)."""
        key = (self.it, split, n)
        if not fresh and self._report_cache and self._report_cache[0] == key and not self.has_pending:
            return self._report_cache[1]
        examples = list(self.task.examples(split))[:n]
        rewards, correct, _ = self._score(examples, "report")
        record = {"it": self.it, "split": split, "n": len(examples), "reward": float(np.mean(rewards)),
                  "accuracy": float(np.mean(correct)), "evals_es": self.evals["es"],
                  "evals_agent": self.evals["agent"], "tokens_es": self.tokens["es"],
                  "tokens_agent": self.tokens["agent"],
                  # which problems were solved, in order: accuracy by difficulty can be worked out later
                  "solved": "".join("1" if ok else "0" for ok in correct)}
        record.update(self._choice_metrics(examples))
        self._write_metric("report", record)
        if not self.has_pending:
            self._report_cache = (key, record)
        return record

    def _choice_metrics(self, examples: Sequence[Any]) -> dict:
        """Metrics for a task with a closed label set (LaMP-2), from the most likely label per example.

        Every label is scored. Used by reports only, and counted with the reports' evaluations."""
        if not hasattr(self.task, "choice_inputs") or not examples:
            return {}
        groups = [self.task.choice_inputs(e) for e in examples]
        if any(g is None for g in groups):
            return {}
        outputs, n_tokens = self.backend.loglik([r for g in groups for r in g])
        predicted, k = [], 0
        for g in groups:
            predicted.append(self.task.choose(g, outputs[k:k + len(g)]))
            k += len(g)
        self.evals["report"] += k
        self.tokens["report"] += int(n_tokens)
        return self.task.choice_metrics(examples, predicted)

    def finish(self) -> None:
        """Record the final weight checksum, close the journal with `end` and release the run directory."""
        self._journal_fingerprint()
        self.journal.append({"k": "end", "it": self.it, "evals_es": self.evals["es"],
                             "evals_agent": self.evals["agent"]})
        self.close()

    def log_event(self, kind: str, record: dict) -> None:
        """Add a line to metrics.jsonl (used by the training loop for what the agent reports about its turn)."""
        self._write_metric(kind, {"it": self.it, **record})

    def _write_metric(self, kind: str, record: dict) -> None:
        if self.run_dir:
            with (self.run_dir / "metrics.jsonl").open("a") as f:
                f.write(json.dumps({"kind": kind, **record}, default=str) + "\n")


class _RunLock:
    """Check the recorded lock owner before writing to a run directory.

    Both active and interrupted runs can have a journal without an `end` record. The runtime refuses
    the run if the recorded owner is another live local process or is on a different host.
    """

    def __init__(self, run_dir: Path):
        self.path = run_dir / "run.lock"
        self.owner = {"pid": os.getpid(), "host": socket.gethostname()}
        run_dir.mkdir(parents=True, exist_ok=True)
        try:
            holder = json.loads(self.path.read_text())
        except (OSError, ValueError):
            holder = None
        if holder and holder != self.owner and self._alive(holder):
            raise FileExistsError(
                f"{run_dir} is in use by process {holder.get('pid')} on {holder.get('host')}. If that process is "
                f"gone, delete {self.path}.")
        self.path.write_text(json.dumps(self.owner))
        atexit.register(self.release)

    def _alive(self, holder: dict) -> bool:
        if holder.get("host") != self.owner["host"]:
            return True  # cannot check another machine: assume it is running
        try:
            os.kill(int(holder["pid"]), 0)
        except ProcessLookupError:
            return False
        except (PermissionError, KeyError, ValueError, TypeError):
            return True
        return True

    def release(self) -> None:
        try:
            if json.loads(self.path.read_text()) == self.owner:
                self.path.unlink()
        except (OSError, ValueError):
            pass


#### ---- request validation ---- ####


def _number(x, what: str, lo: float, hi: float) -> float:
    try:
        usable = not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(x)
    except OverflowError:  # an integer too large for a float
        usable = False
    if not usable:
        raise ValueError(f"{what} must be a finite number, got {str(x)[:40]}")
    if not lo <= x <= hi:
        raise ValueError(f"{what} must be between {lo:g} and {hi:g}, got {x!r}")
    return float(x)


def _integer(x, what: str, lo: int, hi: int | None = None) -> int:
    if isinstance(x, float) and math.isfinite(x) and x == int(x):
        x = int(x)  # JSON writers often send 8.0 for 8
    if isinstance(x, bool) or not isinstance(x, int):
        raise ValueError(f"{what} must be an integer, got {x!r}")
    if x < lo or (hi is not None and x > hi):
        raise ValueError(f"{what} must be {'at least ' + str(lo) if hi is None else f'between {lo} and {hi}'}, got {x}")
    return x


def _pair(x, what: str) -> tuple:
    if not isinstance(x, (list, tuple)) or len(x) != 2:
        raise ValueError(f"{what}: every span is [start, stop]")
    return x[0], x[1]


def _patterns(x, what: str) -> list[str]:
    if isinstance(x, str):
        x = [x]
    if not isinstance(x, (list, tuple)) or not x or not all(isinstance(p, str) for p in x):
        raise ValueError(f"{what} must be a glob pattern or a non-empty list of them")
    return list(x)


def _only(args: dict, allowed: tuple[str, ...], where: str) -> None:
    unknown = sorted(str(k) for k in set(args) - set(allowed))
    if unknown:
        raise ValueError(f"{where}: unknown argument(s) {unknown}; allowed: {list(allowed)}")


def step_seconds(row: dict) -> float:
    """Wall-clock seconds of one optimizer step: `iteration_s`, or the sum of its parts in rows without it."""
    if row.get("iteration_s") is not None:
        return float(row["iteration_s"])
    return float(sum(row.get(k, 0.0) or 0.0 for k in ("score_s", "perturb_s", "update_s")))


def _brief_directions(settings: dict) -> dict:
    """Settings shortened for display: direction `signs` become counts, a program its id and length.

    `signs` run to 1024 characters; `inspect program` shows the source."""
    if settings.get("program"):
        settings = {**settings, "program": f"<program {program_id(settings['program'])}, "
                                           f"{len(settings['program'])} characters>"}
    if not any("signs" in w for d in settings.get("directions") or () for w in d.get("windows", ())):
        return settings
    directions = [{**d, "windows": [{**{k: v for k, v in w.items() if k != "signs"},
                                     "signs": {"+": w["signs"].count("+"), "-": w["signs"].count("-")}}
                                    if "signs" in w else w for w in d["windows"]]}
                  for d in settings["directions"]]
    return {**settings, "directions": directions}


def _window_args(args: dict, optional: tuple[str, ...], where: str) -> dict:
    """Pick {group, rows: [start, stop], cols: [start, stop]} plus `optional` keys out of a request."""
    required = ("group", "rows", "cols")
    _only(args, required + optional, where)
    missing = [k for k in required if k not in args]
    if missing:
        raise ValueError(f"{where}: missing {missing}; expected group, rows=[start, stop], cols=[start, stop]")
    if not isinstance(args["group"], str):
        raise ValueError(f"{where}: group must be a name")
    return {k: args[k] for k in required + optional if k in args}


def _new_problem() -> dict:
    return {"seen": 0, "members": 0, "solved": 0, "r_sum": 0.0, "r_sq": 0.0, "last_it": None,
            "last_solved_frac": None, "last_reward_sd": None}


def _problem_summary(rows: list[dict]) -> dict:
    """How many training problems the perturbed models solve never, sometimes or always (of those scored)."""
    scored = [r for r in rows if r.get("solved_frac") is not None]
    return {"scored": len(scored), "never": sum(r["solved_frac"] == 0 for r in scored),
            "sometimes": sum(0 < r["solved_frac"] < 1 for r in scored),
            "always": sum(r["solved_frac"] == 1 for r in scored)}
