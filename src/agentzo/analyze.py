"""Compare finished (or running) runs at equal evaluations.

    python -m agentzo.analyze "$WORK"/countdown/* --target 0.30 --plot accuracy.png

A run contributes one point per `report` line in its metrics.jsonl, so launch runs with --report-every N
--report-split test to get a curve. The x-axis counts examples scored by the optimizer and those the agent
asks to evaluate. Methods can score different numbers of examples per iteration.

The accuracy-at-budget column uses each run's last report within the shared evaluation budget. With repeated
tests, an unusually high score can inflate `best` and make `evals to <target>` appear smaller.

Countdown runs are compared on the test problems they all share: the test set follows the validation set, whose
size can differ between runs (--val-n). A run whose test set starts earlier is rescored from the per-problem
results its reports record; a report without them is left out, with a note.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

# Each arm keeps the same colour across plots.
# The palette is checked for colour-blind separation; two colours are light on white, so the legend and the
# printed table carry identity too.
ARMS = {"none": ("plain QES", "#2a78d6"), "cosine": ("sigma schedule", "#eb6834"),
        "bandit": ("block bandit", "#1baf7a"), "llm": ("LLM agent", "#eda100")}
SURFACE, INK, INK_SOFT, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"


def _meta(run_dir: Path) -> dict:
    journal = (run_dir / "journal.jsonl").read_text().splitlines()
    if not journal:
        raise ValueError(f"{run_dir}: empty journal")
    return json.loads(journal[0])


def test_start(meta: dict) -> int | None:
    """Index in Countdown's problem list of the run's first test problem (None for other tasks)."""
    if meta.get("task") != "countdown":
        return None
    from .tasks.countdown import N_TRAIN, N_VAL_BEFORE
    return N_TRAIN + (meta.get("settings", {}).get("val_n") or N_VAL_BEFORE)


def restrict_test(lines: list[dict], skip: int) -> int:
    """Rescore a run's test reports, in place, on its test problems after the first `skip`.

    A report that does not record which problems it solved is removed. Returns how many were removed."""
    if skip <= 0:
        return 0
    kept, dropped = [], 0
    for r in lines:
        if r.get("kind") == "report" and r.get("split") == "test":
            if not r.get("solved") or len(r["solved"]) <= skip:
                dropped += 1
                continue
            solved = r["solved"][skip:]
            r.update(n=len(solved), accuracy=solved.count("1") / len(solved), solved=solved, reward=None)
        kept.append(r)
    lines[:] = kept
    return dropped


def load(run_dir: str | Path, split: str, test_from: int | None = None) -> dict:
    """One run's summary. `test_from`: score Countdown test reports on the problems from this index on."""
    run_dir = Path(run_dir)
    meta = _meta(run_dir)
    lines = []
    for line in (run_dir / "metrics.jsonl").read_text().splitlines():
        try:
            lines.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # a line being written
    start = test_start(meta)
    dropped = restrict_test(lines, test_from - start) if test_from is not None and start is not None else 0
    points = {}  # evaluations -> accuracy; a later report at the same budget replaces an earlier one
    for r in lines:
        if r["kind"] == "report" and r["split"] == split:
            points[r["evals_es"] + r["evals_agent"]] = r["accuracy"]
    steps = [r for r in lines if r["kind"] == "es"]
    turns = [r for r in lines if r["kind"] == "agent_turn" and r.get("controller") == "llm"]
    last = steps[-1] if steps else {}
    asked = meta.get("agent_model")
    seconds = {k: sum(r.get(k, 0.0) for r in steps) for k in ("score_s", "perturb_s", "update_s")}
    return {
        "path": run_dir, "lines": lines, "test_from": test_from if start is not None and test_from is not None else start,
        "dropped_reports": dropped, "rescored": start is not None and test_from is not None and test_from > start
        and any(r["kind"] == "report" and r["split"] == "test" for r in lines),
        "dir": run_dir.name, "arm": meta.get("agent", "none"), "seed": meta.get("seed"),
        "task": meta.get("task"), "model": meta.get("model") or "", "max_evals": meta.get("max_evals"),
        "curve": sorted(points.items()),
        "iterations": len(steps),
        "evals": last.get("evals_es", 0) + last.get("evals_agent", 0),
        "agent_evals": last.get("evals_agent", 0),
        "agent_tokens": max((t.get("tokens_total", 0) for t in turns), default=0),
        "turns": {"completed": sum(not ({"failed", "skipped"} & set(t)) for t in turns),
                  "failed": sum("failed" in t for t in turns),
                  "cut": sum(bool(t.get("cut")) for t in turns),
                  "skipped": sum("skipped" in t for t in turns),
                  # a dated snapshot of the model asked for (OpenAI answers "<id>-2026-...") is not another model
                  "other model": sum(any(m != asked and not m.startswith(asked + "-") for m in t.get("models", []))
                                     for t in turns) if asked else 0},
        "peak_gib": max((r["peak_gib"] for r in steps), default=0.0),
        # the optimizer's own memory: allocated above the model where recorded, else reserved above it
        "over_base_gib": max((r.get("over_base_alloc_gib", r.get("over_base_gib", 0.0)) for r in steps), default=0.0),
        # share of the optimizer's time that is not forward passes
        "overhead": (seconds["perturb_s"] + seconds["update_s"]) / max(1e-9, sum(seconds.values())),
    }


def load_runs(run_dirs, split: str) -> list[dict]:
    """Load runs for comparison; Countdown runs are scored on the test problems they all share."""
    starts = []
    for run_dir in run_dirs:
        try:
            starts.append(test_start(_meta(Path(run_dir))))
        except (OSError, ValueError):
            pass
    common = max((s for s in starts if s is not None), default=None)
    runs = []
    for run_dir in run_dirs:
        try:
            runs.append(load(run_dir, split, test_from=common))
        except (OSError, ValueError, KeyError) as e:
            print(f"skipping {run_dir}: {e}")
    rescored = [r["dir"] for r in runs if r["rescored"]]
    if rescored and split == "test":
        print(f"note: test accuracy is on the test problems all these runs share (problems {common} on); "
              f"rescored from per-problem results: {rescored}")
    dropped = {r["dir"]: r["dropped_reports"] for r in runs if r["dropped_reports"]}
    if dropped and split == "test":
        print(f"note: test reports without per-problem results cannot be rescored and were left out: {dropped}")
    return runs


def accuracy_at(curve: list[tuple[int, float]], budget: int) -> float | None:
    """Accuracy at the last report made within `budget` evaluations."""
    within = [acc for evals, acc in curve if evals <= budget]
    return within[-1] if within else None


def evals_to_reach(curve: list[tuple[int, float]], target: float) -> int | None:
    """Evaluations at the first report where accuracy was at least `target` (as fine as the report interval)."""
    return next((evals for evals, acc in curve if acc >= target), None)


def common_budget(runs: list[dict]) -> int:
    """The budget to compare at: the one the runs were given if they share it, else the shortest run's reach."""
    declared = {r["max_evals"] for r in runs}
    if len(declared) == 1 and None not in declared:
        return declared.pop()
    return min((r["curve"][-1][0] for r in runs if len(r["curve"]) >= 2), default=0)


def _grid(rows: list[list[str]]) -> str:
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(cell.ljust(w) for cell, w in zip(row, widths)).rstrip() for row in rows)


def table(runs: list[dict], target: float | None) -> str:
    budget = common_budget(runs)
    head = ["run", "arm", "seed", "iters", "evals", f"acc@{_compact(budget)}", "final", "best"]
    if target is not None:
        head.append(f"evals to {target:g}")
    head += ["agent evals", "agent tokens", "turns ok/failed/cut/skipped/other model", "peak GiB", "over base",
             "non-forward time"]
    rows = [head]
    for r in runs:
        accs = [acc for _, acc in r["curve"]]
        at = accuracy_at(r["curve"], budget)
        row = [r["dir"], ARMS.get(r["arm"], (r["arm"],))[0], str(r["seed"]), str(r["iterations"]), _compact(r["evals"]),
               "-" if at is None else f"{at:.3f}", f"{accs[-1]:.3f}" if accs else "-", f"{max(accs):.3f}" if accs else "-"]
        if target is not None:
            reached = evals_to_reach(r["curve"], target)
            row.append("not reached" if reached is None else _compact(reached))
        t = r["turns"]
        row += [_compact(r["agent_evals"]), _compact(r["agent_tokens"]),
                "/".join(str(t[k]) for k in ("completed", "failed", "cut", "skipped", "other model")),
                f"{r['peak_gib']:.2f}", f"{r['over_base_gib']:.2f}", f"{r['overhead']:.0%}"]
        rows.append(row)
    return _grid(rows)


def by_arm(runs: list[dict], target: float | None) -> str:
    """One line per arm: accuracy at the budget across its seeds."""
    budget = common_budget(runs)
    head = ["arm", "runs", f"acc@{_compact(budget)} mean", "min", "max"]
    if target is not None:
        head += [f"reached {target:g}", "mean evals to it"]
    rows = [head]
    for arm in dict.fromkeys(r["arm"] for r in runs):
        mine = [r for r in runs if r["arm"] == arm]
        accs = [a for a in (accuracy_at(r["curve"], budget) for r in mine) if a is not None]
        row = [ARMS.get(arm, (arm,))[0], str(len(mine))]
        row += [f"{sum(accs) / len(accs):.3f}", f"{min(accs):.3f}", f"{max(accs):.3f}"] if accs else ["-", "-", "-"]
        if target is not None:
            reached = [e for e in (evals_to_reach(r["curve"], target) for r in mine) if e is not None]
            row += [f"{len(reached)}/{len(mine)}", _compact(sum(reached) / len(reached)) if reached else "-"]
        rows.append(row)
    return _grid(rows)


def _compact(n: float) -> str:
    for size, unit in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(n) >= size:
            return f"{n / size:.3g}{unit}"
    return f"{n:.0f}"


def plot(runs: list[dict], path: str | Path, split: str, target: float | None = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    runs = [r for r in runs if len(r["curve"]) >= 2]
    if not runs:
        raise SystemExit("nothing to plot: no run has two or more report points on this split")
    unknown = sorted({r["arm"] for r in runs} - set(ARMS))
    if unknown:
        raise SystemExit(f"no colour assigned to arm(s) {unknown}; add them to ARMS")

    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    ends = {}
    for r in runs:
        name, colour = ARMS[r["arm"]]
        xs, ys = zip(*r["curve"])
        ax.plot(xs, ys, color=colour, linewidth=2, solid_capstyle="round", solid_joinstyle="round",
                label=name if r["arm"] not in ends else None, zorder=3)
        ax.plot(xs[-1], ys[-1], "o", color=colour, markersize=7, markeredgecolor=SURFACE, markeredgewidth=2, zorder=4)
        ends.setdefault(r["arm"], []).append((xs[-1], ys[-1]))

    # Name the lines at their right-hand ends when there are few arms and the ends are far enough apart
    # to label without stacking; otherwise the legend carries it alone.
    low, high = ax.get_ylim()
    tips = sorted((max(points)[1], arm) for arm, points in ends.items())
    spaced = all(b[0] - a[0] > 0.05 * (high - low) for a, b in zip(tips, tips[1:]))
    if len(ends) <= 4 and spaced and all(len(points) == 1 for points in ends.values()):
        for arm, points in ends.items():
            ax.annotate(ARMS[arm][0], points[0], xytext=(8, 0), textcoords="offset points", va="center",
                        color=INK, fontsize=8)
        ax.margins(x=0.16)
    ax.set_xlim(left=0)  # evaluations cannot be negative
    if target is not None:
        ax.axhline(target, color=INK_SOFT, linewidth=1, zorder=2)
        ax.annotate(f"target {target:g}", (0, target), xytext=(4, 4), textcoords="offset points",
                    color=INK_SOFT, fontsize=8)

    ax.set_xlabel("evaluations (examples scored on the device)", color=INK_SOFT, fontsize=9)
    ax.set_ylabel(f"accuracy on the {split} split", color=INK_SOFT, fontsize=9)
    title = " / ".join(sorted({f"{r['task']} {r['model']}".strip() for r in runs}))
    ax.set_title(f"Accuracy against on-device evaluations ({title})", color=INK, fontsize=10, loc="left")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: _compact(v)))
    ax.grid(True, color=GRID, linewidth=0.8, linestyle="-", zorder=0)
    ax.tick_params(colors=INK_SOFT, labelsize=8, length=0)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(side == "bottom")
    ax.spines["bottom"].set_color(GRID)
    if len(ends) >= 2:
        ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m agentzo.analyze", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path, help="run directories")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--target", type=float, help="accuracy to report evaluations-to-reach for")
    parser.add_argument("--plot", type=Path, help="write an accuracy-versus-evaluations figure to this file")
    args = parser.parse_args(argv)
    runs = load_runs(args.runs, args.split)
    if not runs:
        raise SystemExit("no usable runs")
    print(table(runs, args.target))
    if len({r["arm"] for r in runs}) < len(runs):  # some arm has several seeds
        print("\n" + by_arm(runs, args.target))
    short = [r["dir"] for r in runs if len(r["curve"]) < 2]
    if short:
        print(f"\nnote: fewer than two '{args.split}' reports in {short}; "
              f"run with --report-every N --report-split {args.split} to get a curve")
    if len({r["max_evals"] for r in runs}) > 1:
        print("\nnote: these runs were given different evaluation budgets; compared at the shortest run's reach")
    if args.plot:
        plot(runs, args.plot, args.split, args.target)
        print(f"\nwrote {args.plot}")


if __name__ == "__main__":
    main()
