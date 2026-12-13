"""Countdown figure: test accuracy of the six arms (results/countdown.json, written by experiments/countdown/compare.py).

  python results/plot_countdown.py [results/countdown.json ...] [OUT.png|OUT.pdf] [--autoscale]

(a) test accuracy against on-device evaluations, mean +- s.d. over seeds;
(b) final accuracy against GPU hours to the final report, a small dot per seed and a large dot per arm mean.
With several JSON files, each arm is taken from the first file that has it.
"""
import json
import statistics as st
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MultipleLocator

# Colour = checkpoint, line style / marker fill = optimizer (agent solid, plain ES dashed/hollow).
RED, BLUE, YELLOW = "#A31F34", "#257de0", "#f2a600"
ARMS = [  # key in the JSON, label, colour, agent?
    ("none_stock", "public GPTQ (4-bit) + plain ES", YELLOW, False),
    ("none_gptq", "our GPTQ (4-bit) + plain ES", BLUE, False),
    ("none_planA", "data-chosen mixed-bit + plain ES (ours)", RED, False),
    ("agent_stock", "public GPTQ (4-bit) + agentic opt (ours)", YELLOW, True),
    ("agent_gptq", "our GPTQ (4-bit) + agentic opt (ours)", BLUE, True),
    ("agent_planA", "data-chosen mixed-bit + agentic opt (ours)", RED, True),
]
LABEL_PLACE = {"none_planA": "right", "agent_stock": "above"}
INK, INK2, GRID, AXIS = "#40464C", "#666666", "#e7e7e7", "#c2c2c2"
STEP = 50_000
GRIDX = list(range(0, 1_000_001, STEP))

plt.rcParams.update({
    "font.family": "cmss10", "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
    "font.size": 20, "axes.labelsize": 22, "xtick.labelsize": 20, "ytick.labelsize": 20,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": AXIS, "axes.linewidth": 1.2, "pdf.fonttype": 42,
})


def curve(run):
    """Accuracy (%) on the 50k grid. Carry forward the last accuracy if no report falls within 25k."""
    pts = sorted((int(k), v * 100) for k, v in run["acc"].items())
    out, last = [], None
    for g in GRIDX:
        near = [a for e, a in pts if abs(e - g) <= STEP // 2]
        last = near[-1] if near else last
        out.append(last)
    return out


def main(srcs, dst, autoscale=False):
    data = {}
    for src in srcs:  # an arm comes from the first table that has it
        for key, runs in json.loads(Path(src).read_text()).items():
            data.setdefault(key, runs)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14.3, 4.1), sharey=True,
                                 gridspec_kw={"width_ratios": [1.55, 1], "wspace": 0.08})
    for a in (ax, bx):
        a.grid(axis="y", color=GRID, linewidth=1.2)
        a.set_axisbelow(True)
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(length=0, pad=8)

    handles = []
    for key, label, colour, agent in ARMS:
        runs = list(data[key].values())
        curves = [curve(r) for r in runs]
        mean = [st.mean(c) for c in zip(*curves)]
        sd = [st.stdev(c) for c in zip(*curves)]
        x = [g / 1e6 for g in GRIDX]
        ls = "-" if agent else (0, (4, 2.5))
        ax.fill_between(x, [m - s for m, s in zip(mean, sd)], [m + s for m, s in zip(mean, sd)],
                        color=colour, alpha=0.09, linewidth=0)
        ax.plot(x, mean, color=colour, linewidth=3.5, linestyle=ls, solid_capstyle="round",
                dash_capstyle="round")

        finals = [(r["final"][2], r["final"][1] * 100) for r in runs]
        face = colour if agent else "white"
        bx.scatter([h for h, _ in finals], [a for _, a in finals], s=70, color=colour, alpha=0.45,
                   linewidths=0, zorder=2, clip_on=False)
        mh, ma = st.mean(h for h, _ in finals), st.mean(a for _, a in finals)
        bx.scatter([mh], [ma], s=260, facecolor=face, edgecolor=colour if not agent else "white",
                   linewidths=3 if not agent else 2.5, zorder=3, clip_on=False)
        handles.append(Line2D([], [], color=colour, linewidth=3.5, linestyle=ls, marker="o",
                              markersize=13, markerfacecolor=face, markeredgecolor=colour,
                              markeredgewidth=2.5, label=label))
        # Direct label on each arm mean in (b): to its left by default, above it on the floor, and elsewhere where
        # two arms' means sit at nearly the same time (planA with and without the agent; stock likewise).
        place = "above" if ma < 1 else LABEL_PLACE.get(key, "left")
        offset, va, ha = {"left": ((-16, 0), "center", "right"), "right": ((16, 0), "center", "left"),
                          "above": ((0, 18), "bottom", "center"), "below": ((0, -18), "top", "center")}[place]
        bx.annotate(f"{ma:.1f}%", (mh, ma), xytext=offset, textcoords="offset points", va=va, ha=ha,
                    fontsize=20, color=INK)

    ax.set_xlim(0, 1.0)
    ax.set_ylim(bottom=0)
    if not autoscale:
        ax.set_ylim(top=20)
        ax.yaxis.set_major_locator(MultipleLocator(5))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.xaxis.set_major_locator(MultipleLocator(0.25))
    ax.xaxis.set_major_formatter(FuncFormatter(
        lambda v, _: "0" if v == 0 else ("1M" if v == 1 else f"{v * 1000:.0f}K")))
    ax.set_xlabel("On-device evaluations")
    ax.set_ylabel("Countdown test accuracy")
    ax.set_title("(a) Accuracy during training", loc="left", fontsize=22, color=INK, pad=14)

    bx.set_xlim(left=0)
    if not autoscale:
        bx.set_xlim(right=12)
        bx.xaxis.set_major_locator(MultipleLocator(3))
    bx.set_xlabel("GPU hours to final report")
    bx.set_title("(b) Final accuracy vs. time", loc="left", fontsize=22, color=INK, pad=14)

    # Two legend columns, filled column by column: plain ES on the left, agentic optimization on the right
    # (3 arms each).
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=20,
               bbox_to_anchor=(0.5, 0.97), handlelength=2.6, columnspacing=2.4)
    fig.savefig(dst, bbox_inches="tight", pad_inches=0.05)
    print("wrote", dst)


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    out = [a for a in sys.argv[1:] if a.endswith((".pdf", ".png"))]
    src = [a for a in sys.argv[1:] if a.endswith(".json")] or [here / "countdown.json"]
    main(src, out[0] if out else here / "countdown.png", autoscale="--autoscale" in sys.argv[1:])
