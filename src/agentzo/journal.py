"""Append-only log of everything that changed the weights.

A trained model is the base checkpoint plus this log. ES updates are stored as (seed, coefficient) pairs and the
agent's direct edits as the values written. A step whose noise came from an agent-written program names it
(`noise`); its source is in the `config` record that committed it. `mark` records the best-validation weights as
the point to return to, and `back` a return to them.

The first record describes the run. A finished run ends with an `end` record.

The journal records a checksum of the base weights. Load a fresh copy of the base checkpoint before calling `replay()`.
During replay, each recorded checksum is compared with the one computed from the reconstructed weights.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Callable, Iterable


class ReplayMismatch(RuntimeError):
    pass


class Journal:
    def __init__(self, path: str | Path | None = None, overwrite: bool = False):
        self.path = Path(path) if path else None
        self.records: list[dict] = []
        if self.path:
            if self.path.exists() and self.path.stat().st_size and not overwrite:
                raise FileExistsError(
                    f"{self.path} already holds a run. The journal is the trained model, so it is not "
                    "overwritten by default: pick another run directory or pass overwrite.")
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text("")

    @classmethod
    def reopen(cls, path: str | Path) -> "Journal":
        """Open an existing journal to continue it. A final line cut off by a crash is dropped."""
        journal = cls()
        journal.path = Path(path)
        text = journal.path.read_text()
        lines = [line for line in text.splitlines() if line.strip()]
        try:
            journal.records = [json.loads(line) for line in lines]
            damaged = bool(text) and not text.endswith("\n")  # complete, but the next append would join it
        except json.JSONDecodeError:
            journal.records = [json.loads(line) for line in lines[:-1]]  # only the tail may be damaged
            damaged = True
        if damaged:
            tmp = journal.path.with_suffix(".jsonl.tmp")
            tmp.write_text("".join(json.dumps(r) + "\n" for r in journal.records))
            os.replace(tmp, journal.path)
        return journal

    def append(self, record: dict) -> None:
        self.records.append(record)
        if self.path:
            with self.path.open("a") as f:
                f.write(json.dumps(record) + "\n")

    @staticmethod
    def load(path: str | Path, tolerate_cut_tail: bool = False) -> list[dict]:
        """Read a journal without changing it. `tolerate_cut_tail` skips a final line cut off by a crash."""
        lines = [line for line in Path(path).read_text().splitlines() if line.strip()]
        try:
            return [json.loads(line) for line in lines]
        except json.JSONDecodeError:
            if not tolerate_cut_tail:
                raise
            return [json.loads(line) for line in lines[:-1]]


def replay(records: Iterable[dict], engine: Callable[..., object]) -> dict:
    """Apply `records` through `engine(method, **kwargs)`.

    Returns the number of matching weight checksums (`verified`), the number of ES updates applied
    (`iterations`) and whether the log includes an `end` record (`ended`). The first checksum covers
    the base model. Any checksum mismatch raises ReplayMismatch.
    """
    verified = iterations = 0
    ended = False
    for r in records:
        kind = r["k"]
        if kind == "engine":
            engine("configure", **{k: v for k, v in r.items() if k != "k"})
        elif kind == "config" and r.get("program"):
            engine("load_program", source=r["program"])  # its perturb() may draw the noise of later steps
        elif kind == "es":
            engine("update", coeffs=r["coeffs"], sigma=r["sigma"], alpha=r["alpha"], active=r["active"],
                   plan=r.get("plan"), directions=r.get("directions"),
                   **({"noise": r["noise"]} if r.get("noise") else {}))
            iterations += 1
        elif kind == "edit":
            engine("edit", group=r["group"], rows=r["rows"], cols=r["cols"], values=r["values"])
            engine("discard")
        elif kind == "mark":
            engine("mark")
        elif kind == "back":
            engine("back_to_mark")
        elif kind == "fp":
            got = engine("fingerprint")
            if got != r["value"]:
                where = "the base model" if r["it"] == 0 and iterations == 0 else f"iteration {r['it']}"
                raise ReplayMismatch(f"weights differ from the journal at {where}: "
                                     f"fingerprint {got}, journal says {r['value']}")
            verified += 1
        elif kind == "end":
            ended = True
    return {"verified": verified, "iterations": iterations, "ended": ended}
