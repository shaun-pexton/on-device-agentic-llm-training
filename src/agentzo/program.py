"""Optimizer code written by the agent (as in reactive optimizers, Bai et al. 2026).

The agent may commit one Python program that defines any of these functions; the runtime calls them, and
anything the program leaves out keeps its default (so a run without a program is plain QES):

    select(ctx)                          -> list of training-problem indices to score this iteration
    schedule(ctx)                        -> dict of this iteration's settings (sigma, alpha, population, active,
                                            train_batch, scale, focus, shaping, coeff_clip) plus optional
                                            "noise": a JSON object handed to perturb() as `params`
    perturb(group, shape, sigma, gen, params) -> float tensor of `shape`: the perturbation, in code units, before
                                            stochastic rounding. `gen` is a seeded torch.Generator: use it (and
                                            nothing else) for randomness, because the update regenerates every
                                            perturbation from its seed
    shape(diffs, ctx)                    -> one coefficient per mirrored pair, from the pairs' fitness differences
    wake(ctx)                            -> a reason (str) to consult the agent before its next turn, or None

`ctx` is a plain dict built once per iteration and shared by its select(), schedule() and shape() (wake() gets its own;
see Runtime.program_context); `ctx["state"]` is a dict the program
may keep things in between calls (JSON only, kept across resumes, reset when the program changes).

The program runs in the training process with a reduced set of builtins and imports. That keeps it from reaching
files or the test split by accident; it is not a security boundary against hostile code.
"""
from __future__ import annotations

import builtins
import hashlib
import json
import math
import signal
import threading
import time
from typing import Any, Callable

HOOKS = ("select", "schedule", "perturb", "shape", "wake")
MAX_SOURCE_CHARS = 20_000
MAX_STATE_CHARS = 20_000
HOST_HOOK_SECONDS = 5.0  # select / schedule / shape / wake, per call
ALLOWED_MODULES = ("math", "statistics", "itertools", "functools", "collections", "heapq", "bisect", "random",
                   "numpy", "torch")
_SAFE_BUILTINS = (
    "abs", "all", "any", "bool", "dict", "divmod", "enumerate", "filter", "float", "frozenset", "int", "isinstance",
    "len", "list", "map", "max", "min", "pow", "range", "reversed", "round", "set", "slice", "sorted", "str", "sum",
    "tuple", "zip", "True", "False", "None", "Exception", "ValueError", "TypeError", "KeyError", "IndexError",
    "ZeroDivisionError", "ArithmeticError", "RuntimeError", "StopIteration", "NotImplementedError", "print")


class ProgramError(ValueError):
    pass


def program_id(source: str) -> str:
    return hashlib.sha256(source.encode()).hexdigest()[:12]


def _import(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name.split(".")[0] not in ALLOWED_MODULES:
        raise ImportError(f"the program may import only {', '.join(ALLOWED_MODULES)}")
    return builtins.__import__(name, globals, locals, fromlist, level)


def compile_program(source: Any) -> dict[str, Callable]:
    """The hooks a program defines, by name. Raises ProgramError for a program that cannot be used."""
    if not isinstance(source, str) or not source.strip():
        raise ProgramError("program must be Python source text")
    if len(source) > MAX_SOURCE_CHARS:
        raise ProgramError(f"program is {len(source)} characters; at most {MAX_SOURCE_CHARS}")
    safe = {name: getattr(builtins, name) for name in _SAFE_BUILTINS if hasattr(builtins, name)}
    safe["__import__"] = _import
    safe["__build_class__"] = builtins.__build_class__
    namespace: dict[str, Any] = {"__builtins__": safe, "__name__": "agent_program"}
    try:
        exec(compile(source, "<agent program>", "exec"), namespace)
    except Exception as e:  # a syntax error, a bad import, an error at the top level
        raise ProgramError(f"program does not load: {type(e).__name__}: {e}") from e
    hooks = {name: namespace[name] for name in HOOKS if callable(namespace.get(name))}
    if not hooks:
        raise ProgramError(f"program defines none of {', '.join(HOOKS)}")
    return hooks


def call_host_hook(fn: Callable, *args, seconds: float = HOST_HOOK_SECONDS):
    """Call a hook, giving up after `seconds` where a timer can interrupt it (the main thread on Unix)."""
    if threading.current_thread() is not threading.main_thread() or not hasattr(signal, "setitimer"):
        return fn(*args)

    def expired(signum, frame):
        raise TimeoutError(f"took longer than {seconds:g} s")

    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        return fn(*args)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def json_value(x: Any, what: str, max_chars: int = MAX_STATE_CHARS) -> Any:
    """`x` as plain JSON (lists, dicts, numbers, strings), or ProgramError."""
    try:
        text = json.dumps(x, allow_nan=False, default=_plain)
    except (TypeError, ValueError) as e:
        raise ProgramError(f"{what} must be plain JSON (numbers, strings, lists, dicts): {e}") from e
    if len(text) > max_chars:
        raise ProgramError(f"{what} is {len(text)} characters as JSON; at most {max_chars}")
    return json.loads(text)


def _plain(x):
    """numpy and torch values, which programs return easily, as Python numbers and lists."""
    if hasattr(x, "tolist"):  # arrays, tensors, and numpy scalars (whose tolist() is the plain number)
        return x.tolist()
    raise TypeError(f"{type(x).__name__} is not JSON")


def finite(x: float) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)


class Timer:
    def __init__(self):
        self.t0 = time.perf_counter()

    @property
    def ms(self) -> float:
        return (time.perf_counter() - self.t0) * 1e3
