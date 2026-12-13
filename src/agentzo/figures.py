"""Diagnostic figures from run directories.

    python -m agentzo.figures "$WORK"/countdown/* --out figures/ --target 0.12

Writes one PNG per figure; a figure that no run has data for is skipped, with a message:

  accuracy_vs_evals.png    test accuracy against on-device evaluations, per run
  accuracy_vs_tokens.png   test accuracy against generated tokens, per run
  accuracy_vs_hours.png    the same against wall-clock hours (optimizer steps and agent turns, not test reports)
  time_split.png           where the time goes: seconds per 1,000 evaluations per run, split into generation,
                           update (noise replay), perturbation and agent turns
  evals_to_target.png      evaluations each run needed to first reach --target accuracy, grouped by arm
  hours_to_target.png      the same in hours
  memory.png               memory on the device per run: the 4-bit model, the optimizer's working memory,
                           and the copy of the best weights the phone keeps (flash, not RAM)
  agent_tokens.png         the agent's cumulative LLM tokens against evaluations, per agent run
  timeline_<run>.png       per agent run: validation accuracy with each committed change marked
  accuracy_by_size.png     final test accuracy by problem size (Countdown: how many numbers), per run

Colours follow the arm (analyze.ARMS). Test accuracy is measured at report points (--report-every); the
to-target figures take the first hit over repeated looks at the test split, so they are optimistic.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .analyze import ARMS, GRID, INK, INK_SOFT, SURFACE, _compact, evals_to_reach, load_runs
from .analyze import plot as plot_accuracy

# Checkpoint sizes measured on an A100; a run's model is matched by name, and runs whose model path names
# none of these are drawn without the model.
MODEL_GIB = {"Qwen2.5-0.5B": 0.43, "Qwen2.5-1.5B": 1.07, "Qwen2.5-3B": 1.93}
EXTRA_COLOURS = {"model": "#8a8984", "optimizer": "#2a78d6", "best copy": "#9fc3ee"}


def _journal(run_dir: Path) -> list[dict]:
    out = []
    for line in (run_dir / "journal.jsonl").read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def _axes(title: str, xlabel: str, ylabel: str, size=(7.2, 4.2)):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=size, dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    ax.set_xlabel(xlabel, color=INK_SOFT, fontsize=9)
    ax.set_ylabel(ylabel, color=INK_SOFT, fontsize=9)
    ax.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.tick_params(colors=INK_SOFT, labelsize=8, length=0)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(side == "bottom")
    ax.spines["bottom"].set_color(GRID)
    return fig, ax, plt


def _save(fig, plt, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {path}")


def _label(run: dict) -> str:
    return f"{ARMS.get(run['arm'], (run['arm'],))[0]} ({run['dir']})"


STYLES = ("-", "--", ":", "-.")  # runs of one arm share its colour and differ by line style


def _styles(runs: list[dict]) -> dict:
    seen: dict = {}
    out = {}
    for run in runs:
        k = seen[run["arm"]] = seen.get(run["arm"], -1) + 1
        out[run["dir"]] = STYLES[k % len(STYLES)]
    return out


def _legend(ax, n: int) -> None:
    if n >= 2:
        ax.legend(frameon=False, fontsize=7, labelcolor=INK, loc="best")


def tokens_at(lines: list[dict]) -> list[tuple[int, int, float]]:
    """(evaluations, generated tokens, accuracy) at each test report.

    A report without token counts takes them from the last optimizer step at or before it."""
    steps = [r for r in lines if r["kind"] == "es"]
    out = []
    for r in lines:
        if r["kind"] != "report" or r["split"] != "test":
            continue
        if "tokens_es" in r:
            tokens = r["tokens_es"] + r.get("tokens_agent", 0)
        else:
            before = [s for s in steps if s["evals_es"] <= r["evals_es"]]
            tokens = (before[-1]["tokens_es"] + before[-1].get("tokens_agent", 0)) if before else 0
        out.append((r["evals_es"] + r["evals_agent"], tokens, r["accuracy"]))
    return out


def accuracy_vs_tokens(runs: list[dict], out: Path) -> None:
    fig, ax, plt = _axes("Accuracy against generated tokens (phone time)", "tokens generated on the device",
                         "test accuracy")
    from matplotlib.ticker import FuncFormatter

    drawn = 0
    styles = _styles(runs)
    for run in runs:
        points = tokens_at(run["lines"])
        if len(points) < 2:
            continue
        _, xs, ys = zip(*points)
        ax.plot(xs, ys, color=ARMS[run["arm"]][1], linestyle=styles[run["dir"]], linewidth=2, label=_label(run),
                zorder=3)
        ax.plot(xs[-1], ys[-1], "o", color=ARMS[run["arm"]][1], markersize=7, markeredgecolor=SURFACE,
                markeredgewidth=2, zorder=4)
        drawn += 1
    if not drawn:
        plt.close(fig)
        print("skipped accuracy_vs_tokens: no run has two test reports")
        return
    ax.set_xlim(left=0)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: _compact(v)))
    _legend(ax, drawn)
    _save(fig, plt, out / "accuracy_vs_tokens.png")


TIME_PARTS = (("score_s", "generating answers", "#2a78d6"), ("update_s", "update (noise replay)", "#e07b39"),
              ("perturb_s", "perturbing", "#9fc3ee"), ("agent_s", "agent turns", "#8a8984"))


def time_parts(lines: list[dict]) -> dict:
    """Hours by part: the optimizer's generation, update and perturbation, and the agent's turns (validation check
    and model replies; zero for runs whose turns were not timed)."""
    hours = {k: 0.0 for k, _, _ in TIME_PARTS}
    for r in lines:
        if r["kind"] == "es":
            for k in ("score_s", "update_s", "perturb_s"):
                hours[k] += (r.get(k) or 0.0) / 3600
        elif r["kind"] == "agent_turn":
            hours["agent_s"] += (r.get("seconds") or 0.0) / 3600
    return hours


def hours_at(lines: list[dict]) -> list[tuple[int, float, float]]:
    """(evaluations, hours, accuracy) at each test report.

    Hours are wall-clock time up to the report: optimizer steps and agent turns, not the test reports themselves."""
    from .runtime import step_seconds

    seconds, out = 0.0, []
    for r in lines:
        if r["kind"] == "es":
            seconds += step_seconds(r)
        elif r["kind"] == "agent_turn":
            seconds += r.get("seconds") or 0.0
        elif r["kind"] == "report" and r["split"] == "test":
            out.append((r["evals_es"] + r["evals_agent"], seconds / 3600, r["accuracy"]))
    return out


def accuracy_vs_hours(runs: list[dict], out: Path) -> None:
    fig, ax, plt = _axes("Accuracy against wall-clock time", "hours (optimizer steps and agent turns)",
                         "test accuracy")
    drawn = 0
    styles = _styles(runs)
    for run in runs:
        points = hours_at(run["lines"])
        if len(points) < 2:
            continue
        _, xs, ys = zip(*points)
        ax.plot(xs, ys, color=ARMS[run["arm"]][1], linestyle=styles[run["dir"]], linewidth=2, label=_label(run),
                zorder=3)
        ax.plot(xs[-1], ys[-1], "o", color=ARMS[run["arm"]][1], markersize=7, markeredgecolor=SURFACE,
                markeredgewidth=2, zorder=4)
        drawn += 1
    if not drawn:
        plt.close(fig)
        print("skipped accuracy_vs_hours: no run has two test reports")
        return
    ax.set_xlim(left=0)
    _legend(ax, drawn)
    _save(fig, plt, out / "accuracy_vs_hours.png")


def hours_to_target(runs: list[dict], target: float, out: Path) -> None:
    fig, ax, plt = _axes(f"Hours to reach {target:.0%} test accuracy (lower is better)", "", "hours")
    arms = [a for a in ARMS if any(r["arm"] == a for r in runs)]
    for x, arm in enumerate(arms):
        reached = [next((h for _, h, acc in hours_at(r["lines"]) if acc >= target), None)
                   for r in runs if r["arm"] == arm]
        hits = [v for v in reached if v is not None]
        if hits:
            ax.bar(x, sum(hits) / len(hits), width=0.6, color=ARMS[arm][1], zorder=3)
            ax.plot([x] * len(hits), hits, "o", color=INK, markersize=4, zorder=4)
        missed = len(reached) - len(hits)
        ax.annotate(f"{len(hits)}/{len(reached)} reached" if missed else f"{len(hits)} run(s)", (x, 0),
                    xytext=(0, -24), textcoords="offset points", ha="center", color=INK_SOFT, fontsize=7)
    ax.set_xticks(range(len(arms)), [ARMS[a][0] for a in arms])
    _save(fig, plt, out / "hours_to_target.png")


def time_split(runs: list[dict], out: Path) -> None:
    """Where each run's hours went, per evaluation spent: generation, update, perturbation, agent turns."""
    rows = []
    for run in runs:
        steps = [r for r in run["lines"] if r["kind"] == "es"]
        if not steps:
            continue
        evals = steps[-1]["evals_es"] + steps[-1]["evals_agent"]
        parts = time_parts(run["lines"])
        if evals and sum(parts.values()):
            rows.append((_label(run), {k: v * 3600 / evals * 1000 for k, v in parts.items()}))
    if not rows:
        print("skipped time_split: no run has timed steps")
        return
    fig, ax, plt = _axes("Seconds per 1,000 evaluations, by part", "", "seconds per 1,000 evaluations",
                         size=(7.2, 0.6 * len(rows) + 2.2))
    ax.set_title(ax.get_title("left"), loc="left", color=INK, fontsize=10, pad=24)  # room for the legend below it
    ax.grid(True, axis="x", color=GRID, linewidth=0.8, zorder=0)
    ax.grid(False, axis="y")
    for y, (_, parts) in enumerate(rows):
        left = 0.0
        for k, label, colour in TIME_PARTS:
            if parts[k] > 0:
                # a 2px surface gap between segments
                ax.barh(y, parts[k], left=left, height=0.6, color=colour, edgecolor=SURFACE, linewidth=2,
                        label=label if y == 0 or not any(rows[i][1][k] for i in range(y)) else None, zorder=3)
            left += parts[k]
        ax.annotate(f"{left:.0f}", (left, y), xytext=(4, 0), textcoords="offset points", va="center",
                    color=INK, fontsize=7)
    ax.set_yticks(range(len(rows)), [label for label, _ in rows], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("seconds per 1,000 evaluations", color=INK_SOFT, fontsize=9)
    ax.set_ylabel("")
    ax.legend(frameon=False, fontsize=7, labelcolor=INK, loc="lower center", bbox_to_anchor=(0.5, 1.02),
              ncol=len(TIME_PARTS))
    _save(fig, plt, out / "time_split.png")


def evals_to_target(runs: list[dict], target: float, out: Path) -> None:
    fig, ax, plt = _axes(f"Evaluations to reach {target:.0%} test accuracy (lower is better)", "",
                         "evaluations")
    from matplotlib.ticker import FuncFormatter

    arms = [a for a in ARMS if any(r["arm"] == a for r in runs)]
    for x, arm in enumerate(arms):
        reached = [evals_to_reach(r["curve"], target) for r in runs if r["arm"] == arm]
        hits = [v for v in reached if v is not None]
        if hits:
            ax.bar(x, sum(hits) / len(hits), width=0.6, color=ARMS[arm][1], zorder=3)
            ax.plot([x] * len(hits), hits, "o", color=INK, markersize=4, zorder=4)
        missed = len(reached) - len(hits)
        ax.annotate(f"{len(hits)}/{len(reached)} reached" if missed else f"{len(hits)} run(s)", (x, 0),
                    xytext=(0, -24), textcoords="offset points", ha="center", color=INK_SOFT, fontsize=7)
    ax.set_xticks(range(len(arms)), [ARMS[a][0] for a in arms])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: _compact(v)))
    _save(fig, plt, out / "evals_to_target.png")


def memory(runs: list[dict], out: Path) -> None:
    fig, ax, plt = _axes("Memory on the device", "GiB", "", size=(7.2, 0.5 + 0.45 * len(runs) + 1.4))
    names = []
    for y, run in enumerate(runs):
        model = next((v for k, v in MODEL_GIB.items() if k in run["model"]), 0.0)
        steps = [r for r in run["lines"] if r["kind"] == "es"]
        optimizer = max((r.get("over_base_alloc_gib", r.get("over_base_gib", 0.0)) for r in steps), default=0.0)
        copy = max((r.get("mark_mib", 0.0) for r in steps), default=0.0) / 1024
        left = 0.0
        for part, value in (("model", model), ("optimizer", optimizer), ("best copy", copy)):
            ax.barh(y, value, left=left, height=0.6, color=EXTRA_COLOURS[part], edgecolor=SURFACE, linewidth=2,
                    label=part if y == 0 else None, zorder=3)
            left += value
        ax.annotate(f"{model + optimizer:.2f} GiB RAM", (left, y), xytext=(4, 0), textcoords="offset points",
                    va="center", color=INK, fontsize=7)
        names.append(_label(run))
    ax.set_yticks(range(len(runs)), names, fontsize=7)
    ax.invert_yaxis()
    ax.margins(x=0.2)
    ax.legend(frameon=False, fontsize=7, labelcolor=INK, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    ax.set_title("Memory on the device", color=INK, fontsize=10, loc="left", pad=22)
    _save(fig, plt, out / "memory.png")


def agent_tokens(runs: list[dict], out: Path) -> None:
    agents = [r for r in runs if r["arm"] == "llm"]
    if not agents:
        print("skipped agent_tokens: no agent run")
        return
    fig, ax, plt = _axes("The agent's LLM tokens", "evaluations", "cumulative tokens")
    from matplotlib.ticker import FuncFormatter

    styles = _styles(agents)
    for run in agents:
        turns = [t for t in run["lines"] if t["kind"] == "agent_turn" and "tokens_total" in t]
        steps = {r["it"]: r["evals_es"] + r["evals_agent"] for r in run["lines"] if r["kind"] == "es"}
        xs = [steps.get(t["it"], steps.get(t["it"] - 1, 0)) for t in turns]
        ax.step(xs, [t["tokens_total"] for t in turns], where="post", linewidth=2, color=ARMS["llm"][1],
                linestyle=styles[run["dir"]], label=_label(run), zorder=3)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: _compact(v)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: _compact(v)))
    _legend(ax, len(agents))
    _save(fig, plt, out / "agent_tokens.png")


def timeline(run: dict, out: Path) -> None:
    """Validation accuracy over the run, with each committed change marked and named."""
    checks = [(r["evals_es"] + r["evals_agent"], r["accuracy"]) for r in run["lines"]
              if r["kind"] == "agent" and r.get("op") == "evaluate" and r.get("split") == "val" and r.get("ok")]
    if len(checks) < 2:
        print(f"skipped timeline for {run['dir']}: fewer than two validation checks")
        return
    evals_at = {r["it"]: r["evals_es"] + r["evals_agent"] for r in run["lines"] if r["kind"] == "es"}
    fig, ax, plt = _axes(f"What the agent did ({run['dir']})", "evaluations", "validation accuracy",
                         size=(9, 4.4))
    from matplotlib.ticker import FuncFormatter

    xs, ys = zip(*checks)
    ax.plot(xs, ys, color=ARMS["llm"][1], linewidth=2, zorder=3)
    meta = next((r for r in run["journal"] if r["k"] == "meta"), {})
    previous: dict = dict(meta.get("config", {}))
    marks: dict = {}  # evaluations -> what changed there (a turn's changes share one mark)
    for r in run["journal"]:
        if r["k"] not in ("config", "back", "edit"):
            continue
        x = evals_at.get(r["it"], evals_at.get(r["it"] - 1, 0))
        if r["k"] == "config":
            now = {k: v for k, v in r.items() if k not in ("k", "it", "why")}
            changed = [k for k in now if now[k] != previous.get(k)]
            previous.update(now)
            text = ", ".join(changed[:3]) or "settings"
        else:
            text = "back to best" if r["k"] == "back" else "edit"
        marks.setdefault(x, [])
        if text not in marks[x]:
            marks[x].append(text)
    span = max(xs) - min(xs) or 1
    last_x = None
    for x, texts in sorted(marks.items()):
        ax.axvline(x, color=GRID, linewidth=1, zorder=1)
        if last_x is not None and x - last_x < 0.015 * span:
            continue  # too close to the previous label to print legibly; the line still marks it
        ax.annotate(" + ".join(texts), (x, 1), xycoords=("data", "axes fraction"), rotation=90, va="top",
                    ha="right", fontsize=6, color=INK_SOFT)
        last_x = x
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: _compact(v)))
    _save(fig, plt, out / f"timeline_{run['dir']}.png")


def accuracy_by_size(runs: list[dict], out: Path, test_examples: list[dict] | None) -> None:
    if not test_examples:
        print("skipped accuracy_by_size: no Countdown test data (pass --countdown-data)")
        return
    finals = []
    for run in runs:
        reports = [r for r in run["lines"] if r["kind"] == "report" and r["split"] == "test" and "solved" in r]
        if reports:
            finals.append((run, reports[-1]["solved"]))
    if not finals:
        print("skipped accuracy_by_size: no test report records which problems it solved")
        return
    sizes = sorted({len(e["numbers"]) for e in test_examples})
    fig, ax, plt = _axes("Final test accuracy by problem size", "numbers in the problem", "test accuracy")
    width = 0.8 / len(finals)
    for k, (run, solved) in enumerate(finals):
        accs = []
        for size in sizes:
            hits = [b == "1" for b, e in zip(solved, test_examples) if len(e["numbers"]) == size]
            accs.append(sum(hits) / len(hits) if hits else 0.0)
        ax.bar([i + k * width for i in range(len(sizes))], accs, width=width * 0.9, color=ARMS[run["arm"]][1],
               label=_label(run), zorder=3)
    ax.set_xticks([i + width * (len(finals) - 1) / 2 for i in range(len(sizes))], [str(s) for s in sizes])
    _legend(ax, len(finals))
    _save(fig, plt, out / "accuracy_by_size.png")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m agentzo.figures", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=Path("figures"))
    parser.add_argument("--target", type=float, help="accuracy for evals_to_target")
    parser.add_argument("--countdown-data", type=Path, default=Path("third_party/qes/data/countdown.json"),
                        help="the Countdown problems, for accuracy by size (test: the problems every run shares)")
    args = parser.parse_args(argv)
    runs = load_runs(args.runs, "test")  # Countdown runs scored on the test problems they share
    for run in runs:
        run["journal"] = _journal(run["path"])
    if not runs:
        raise SystemExit("no usable runs")
    unknown = sorted({r["arm"] for r in runs} - set(ARMS))
    if unknown:
        raise SystemExit(f"no colour assigned to arm(s) {unknown}; add them to analyze.ARMS")
    args.out.mkdir(parents=True, exist_ok=True)
    try:
        plot_accuracy(runs, args.out / "accuracy_vs_evals.png", "test", args.target)
        print(f"wrote {args.out / 'accuracy_vs_evals.png'}")
    except SystemExit as e:
        print(f"skipped accuracy_vs_evals: {e}")
    accuracy_vs_tokens(runs, args.out)
    accuracy_vs_hours(runs, args.out)
    time_split(runs, args.out)
    if args.target is not None:
        evals_to_target(runs, args.target, args.out)
        hours_to_target(runs, args.target, args.out)
    memory(runs, args.out)
    agent_tokens(runs, args.out)
    for run in runs:
        if run["arm"] == "llm":
            timeline(run, args.out)
    start = next((r["test_from"] for r in runs if r["test_from"] is not None), None)
    data = (json.loads(args.countdown_data.read_text())[start:]
            if start is not None and args.countdown_data.exists() else None)
    accuracy_by_size(runs, args.out, data)


if __name__ == "__main__":
    main()
