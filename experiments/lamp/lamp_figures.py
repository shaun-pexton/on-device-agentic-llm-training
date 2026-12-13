"""Summary table (table.json, baseline.json) and diagnostic figures for the LaMP-2 comparison.

  python experiments/lamp/lamp_figures.py RUNS_DIR OUT_DIR [--budget 100000] [--report 20000] [--baseline baseline.json]

RUNS_DIR holds one directory per run, named <arm>-u<user>-s<seed> (experiments/lamp/run.sh). For each metric
(macro-F1, tag accuracy), one figure with three panels:
  (a) test metric against on-device evaluations: per seed the mean over users, then mean +- 1 s.d. over seeds;
  (b) final test metric against wall-clock hours (optimizer steps and agent turns; test reports excluded):
      small dots = seeds (mean over users), large labelled = the arm's mean;
  (c) final test metric per user: per arm the seeds (small) and their mean (large), with each user's
      always-the-favourite-tag value as a dotted grey line.
The reference line shows the score for always predicting each user's most frequent training tag. Compute it
from the LaMP data or pass a saved `baseline.json` with `--baseline`.
The script writes each user's reference score to baseline.json and the metrics, timing, agent usage and memory
for each arm and user to table.json.
"""
import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

# colour = the quantization, filled/solid = the agent, hollow/dashed = plain QES
ARMS = {  # key: (label, colour, agent)
    "stock-none": ("public GPTQ (4-bit) + plain ES", "#555555", False),
    "gptq-none": ("our GPTQ (4-bit) + plain ES", "#2f6fdb", False),
    "planA-none": ("data-chosen mixed-bit + plain ES", "#a3162e", False),
    "gptq-llm": ("our GPTQ (4-bit) + agentic opt (ours)", "#2f6fdb", True),
    "planA-llm": ("data-chosen mixed-bit + agentic opt (ours)", "#a3162e", True),
}
METRICS = {"macro_f1": "test macro-F1", "accuracy": "test tag accuracy"}
DATA = Path(__file__).resolve().parents[2] / "data" / "lamp_time" / "LaMP_2"  # scripts/fetch_lamp.sh


def finished(d: Path) -> bool:
    lines = (d / "journal.jsonl").read_text().strip().splitlines()
    return bool(lines) and json.loads(lines[-1]).get("k") == "end"


def load(d: Path, budget: int, step: int) -> dict:
    rows = [json.loads(l) for l in (d / "metrics.jsonl").read_text().splitlines() if l.strip()]
    meta = json.loads((d / "journal.jsonl").open().readline())
    reports = [r for r in rows if r["kind"] == "report"]
    grid = list(range(0, budget + 1, step))
    # metric at each grid point: the last report taken at or before it (+2% of a step for rounding); the last grid
    # point is the run's final report (a run ends when its next iteration would exceed the budget)
    at = {}
    for g in grid:
        before = [r for r in reports if r["evals_es"] + r["evals_agent"] <= g + 0.02 * step]
        at[g] = before[-1] if before else None
    at[grid[-1]] = reports[-1]
    seconds = 0.0
    for r in rows:
        if r["kind"] == "es":
            seconds += r.get("iteration_s") or (r.get("score_s", 0) + r.get("perturb_s", 0) + r.get("update_s", 0))
        elif r["kind"] == "agent_turn":
            seconds += r.get("seconds") or 0
    turns = [r for r in rows if r["kind"] == "agent_turn"]
    es = [r for r in rows if r["kind"] == "es"]
    return {"at": at, "hours": seconds / 3600, "unit": meta.get("unit_evals"), "max_evals": meta.get("max_evals"),
            "final_evals": reports[-1]["evals_es"] + reports[-1]["evals_agent"],
            "tokens": turns[-1].get("tokens_total", 0) if turns else 0, "turns": len(turns),
            "failed_turns": sum(1 for t in turns if "failed" in t),
            "opt_gib": max((r.get("over_base_alloc_gib") or 0) for r in es) if es else None,
            "mark_mib": max((r.get("mark_mib") or 0) for r in es) if es else None,
            "iterations": es[-1]["it"] + 1 if es else 0}


def majority(user: str, questions: Path, outputs: Path) -> dict:
    from agentzo.tasks.lamp import LampUserTask, macro_f1

    class Tok:  # the baseline needs no tokenizer
        eos_token_id = None

    t = LampUserTask(Tok(), questions, outputs, user=user)
    test = [e["target"] for e in t.examples("test")]
    top = t.majority_baseline()["label"]
    return {"accuracy": sum(g == top for g in test) / len(test), "macro_f1": macro_f1(test, [top] * len(test)),
            "n_test": len(test)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs"), ap.add_argument("out")
    ap.add_argument("--budget", type=int, default=100000), ap.add_argument("--report", type=int, default=20000)
    ap.add_argument("--questions", default=str(DATA / "dev_questions.json"))
    ap.add_argument("--outputs", default=str(DATA / "dev_outputs.json"))
    ap.add_argument("--baseline", help="JSON {user: {accuracy, macro_f1, n_test}} instead of computing it from the data")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    runs, skipped = defaultdict(dict), []  # runs[arm][(user, seed)] = loaded run
    for d in sorted(Path(a.runs).iterdir()):
        arm, _, rest = d.name.rpartition("-u")
        if arm not in ARMS or not (d / "journal.jsonl").exists():
            continue
        if not finished(d):
            skipped.append(d.name); continue
        user, seed = rest.split("-s")
        r = load(d, a.budget, a.report)
        if r["max_evals"] != a.budget:
            raise SystemExit(f"{d.name}: budget {r['max_evals']} differs from {a.budget}; the axis would not be shared")
        runs[arm][(user, int(seed))] = r
    users = sorted({u for arm in runs.values() for u, _ in arm})
    base = (json.loads(Path(a.baseline).read_text()) if a.baseline
            else {u: majority(u, Path(a.questions), Path(a.outputs)) for u in users})
    grid = list(range(0, a.budget + 1, a.report))
    if skipped:
        print("not finished, left out:", ", ".join(skipped))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # a seed counts for an arm only with every user; when arms end up with different seeds, the legend says so
    complete_of = {arm: [s for s in sorted({s for _, s in runs[arm]}) if all((u, s) in runs[arm] for u in users)]
                   for arm in runs}
    uneven = len({tuple(c) for c in complete_of.values()}) > 1
    for arm in runs:
        left = sorted({s for _, s in runs[arm]} - set(complete_of[arm]))
        if left:
            print(f"{arm}: seed(s) {left} lack some users and are left out")
    table = {"users": users, "budget": a.budget, "majority_tag": base, "arms": {}}
    for metric, ylabel in METRICS.items():
        report_field = "choice_accuracy" if metric == "accuracy" else metric
        fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(14.5, 4.2), gridspec_kw={"width_ratios": [1.6, 1, 1.25]})
        present = [arm for arm in ARMS if arm in runs]
        width = 0.8 / max(1, len(present))
        for arm, (label, colour, agent) in ARMS.items():
            if arm not in runs:
                continue
            complete = complete_of[arm]
            if not complete:
                continue
            if uneven:
                label = f"{label} ({len(complete)} seed{'s' if len(complete) > 1 else ''})"
            per_seed = {s: [statistics.mean(runs[arm][(u, s)]["at"][g][report_field] for u in users) for g in grid]
                        for s in complete}
            mean = [statistics.mean(per_seed[s][i] for s in complete) for i in range(len(grid))]
            sd = [statistics.stdev([per_seed[s][i] for s in complete]) if len(complete) > 1 else 0.0
                  for i in range(len(grid))]
            ax.fill_between(grid, [m - e for m, e in zip(mean, sd)], [m + e for m, e in zip(mean, sd)],
                            color=colour, alpha=0.12, linewidth=0)
            ax.plot(grid, mean, color=colour, linestyle="-" if agent else "--", linewidth=2.2,
                    marker="o", markersize=5, markerfacecolor=colour if agent else "white", label=label)
            hours = {s: statistics.mean(runs[arm][(u, s)]["hours"] for u in users) for s in complete}
            finals = {s: per_seed[s][-1] for s in complete}
            for s in complete:
                bx.plot(hours[s], finals[s], "o", color=colour, alpha=0.45, markersize=5,
                        markerfacecolor=colour if agent else "white")
            hm, fm = statistics.mean(hours.values()), statistics.mean(finals.values())
            bx.plot(hm, fm, "o", color=colour, markersize=11, markerfacecolor=colour if agent else "white",
                    markeredgewidth=2)
            bx.annotate(f"{fm:.2f}" if metric == "macro_f1" else f"{fm:.1%}", (hm, fm), textcoords="offset points",
                        xytext=(-10, 0), ha="right", va="center", fontsize=9)
            k = present.index(arm)
            for i, u in enumerate(users):
                x = i - 0.4 + width * (k + 0.5)
                vals = [runs[arm][(u, s)]["at"][grid[-1]][report_field] for s in complete]
                cx.plot([x] * len(vals), vals, "o", color=colour, alpha=0.45, markersize=3.5,
                        markerfacecolor=colour if agent else "white")
                cx.plot(x, statistics.mean(vals), "o", color=colour, markersize=7,
                        markerfacecolor=colour if agent else "white", markeredgewidth=1.6)
            entry = table["arms"].setdefault(arm, {"label": label, "seeds": complete, "per_user": {}})
            entry[metric] = {"final_mean": fm, "final_sd": statistics.stdev(finals.values()) if len(complete) > 1 else 0,
                             "curve_mean": mean, "curve_sd": sd}
            entry["hours_mean"] = hm
            for u in users:
                rs = [runs[arm][(u, s)] for s in complete]
                pu = entry["per_user"].setdefault(u, {})
                pu[metric] = [r["at"][grid[-1]][report_field] for r in rs]
                pu.update(hours=[round(r["hours"], 3) for r in rs], tokens=[r["tokens"] for r in rs],
                          turns=[r["turns"] for r in rs], failed_turns=[r["failed_turns"] for r in rs],
                          optimizer_gib=[r["opt_gib"] for r in rs], mark_mib=[r["mark_mib"] for r in rs],
                          final_evals=[r["final_evals"] for r in rs], iterations=[r["iterations"] for r in rs])
        ref = statistics.mean(base[u][metric] for u in users)
        ax.axhline(ref, color="#999999", linestyle=":", linewidth=1.2, label="always the user's favourite tag")
        ax.set_xlabel("On-device evaluations"), ax.set_ylabel(ylabel)
        ax.set_title("(a) " + ylabel + " during training", loc="left", fontsize=11)
        ax.set_xlim(0, a.budget), ax.set_xticks(grid), ax.grid(alpha=0.25)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}K" if v else "0"))
        bx.set_xlabel(f"Wall-clock hours for {a.budget // 1000}K evaluations")
        bx.set_title("(b) Final " + ylabel.replace("test ", "") + " vs. time", loc="left", fontsize=11)
        bx.set_xlim(left=0), bx.margins(x=0.15), bx.grid(alpha=0.25)
        for i, u in enumerate(users):
            cx.plot([i - 0.42, i + 0.42], [base[u][metric]] * 2, color="#999999", linestyle=":", linewidth=1.4)
        cx.set_xticks(range(len(users)))
        cx.set_xticklabels([f"user {j + 1}\n({base[u]['n_test']} test)" for j, u in enumerate(users)], fontsize=8)
        cx.set_xlim(-0.5, len(users) - 0.5), cx.grid(alpha=0.25, axis="y")
        cx.set_title("(c) Final " + ylabel.replace("test ", "") + " per user", loc="left", fontsize=11)
        if metric == "accuracy":
            for axis in (ax, bx, cx):
                axis.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=3, fontsize=8.5, frameon=False,
                   bbox_to_anchor=(0.5, 1.08))
        fig.tight_layout()
        fig.savefig(out / f"lamp_{metric}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
    (out / "baseline.json").write_text(json.dumps(base, indent=1))
    (out / "table.json").write_text(json.dumps(table, indent=1))
    for arm, e in table["arms"].items():
        print(f"{arm:12s} seeds {e['seeds']}  F1 {e['macro_f1']['final_mean']:.3f} +- {e['macro_f1']['final_sd']:.3f}  "
              f"tag accuracy {e['accuracy']['final_mean']:.3f} +- {e['accuracy']['final_sd']:.3f}  hours {e['hours_mean']:.2f}")
    print("favourite tag:", {u: (round(b["accuracy"], 3), round(b["macro_f1"], 3), b["n_test"]) for u, b in base.items()})


if __name__ == "__main__":
    main()
