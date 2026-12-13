"""LaMP-2 figure: test macro-F1 of the five arms (results/lamp.json, written by experiments/lamp/lamp_figures.py).

  python results/plot_lamp.py [results/lamp.json] [OUT.png|OUT.pdf] [--autoscale]

Panels continue the Countdown figure's (a) and (b):
(c) test macro-F1 against on-device evaluations: per seed the mean over users, then mean +- 1 s.d. over seeds,
    with the score of always answering the user's favourite tag (mean over users);
(d) final macro-F1 against wall-clock hours, a small dot per seed (mean over users) and a large dot per arm mean.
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

# Colour = checkpoint, line style / marker fill = optimizer, as in plot_countdown.py.
RED, BLUE, YELLOW = "#A31F34", "#257de0", "#f2a600"
ARMS = [  # key in table.json, label, colour, agent?
    ("stock-none", "public GPTQ (4-bit) + plain ES", YELLOW, False),
    ("gptq-none", "our GPTQ (4-bit) + plain ES", BLUE, False),
    ("planA-none", "data-chosen mixed-bit + plain ES (ours)", RED, False),
    ("gptq-llm", "our GPTQ (4-bit) + agentic opt (ours)", BLUE, True),
    ("planA-llm", "data-chosen mixed-bit + agentic opt (ours)", RED, True),
]
INK, INK2, GRID, AXIS, FAV = "#40464C", "#666666", "#e7e7e7", "#c2c2c2", "#8a8a8a"

plt.rcParams.update({
    "font.family": "cmss10", "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
    "font.size": 20, "axes.labelsize": 22, "xtick.labelsize": 20, "ytick.labelsize": 20,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": AXIS, "axes.linewidth": 1.2, "pdf.fonttype": 42,
})


def main(src, dst, autoscale=False):
    table = json.loads(Path(src).read_text())
    users, budget = table["users"], table["budget"]
    favourite = st.mean(table["majority_tag"][u]["macro_f1"] for u in users)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14.3, 3.6), sharey=True,
                                 gridspec_kw={"width_ratios": [1.55, 1], "wspace": 0.08})
    for a in (ax, bx):
        a.grid(axis="y", color=GRID, linewidth=1.2)
        a.set_axisbelow(True)
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(length=0, pad=8)

    handles = []
    for key, label, colour, agent in ARMS:
        arm = table["arms"][key]
        curve = arm["macro_f1"]
        mean, sd = curve["curve_mean"], curve["curve_sd"]
        x = [i * budget / (len(mean) - 1) / 1e3 for i in range(len(mean))]
        ls = "-" if agent else (0, (4, 2.5))
        ax.fill_between(x, [m - s for m, s in zip(mean, sd)], [m + s for m, s in zip(mean, sd)],
                        color=colour, alpha=0.09, linewidth=0)
        ax.plot(x, mean, color=colour, linewidth=3.5, linestyle=ls, solid_capstyle="round", dash_capstyle="round")

        # (d): per seed, the mean over users of the final macro-F1 and of the hours
        per_user = arm["per_user"]
        seeds = [(st.mean(per_user[u]["hours"][i] for u in users), st.mean(per_user[u]["macro_f1"][i] for u in users))
                 for i in range(len(arm["seeds"]))]
        face = colour if agent else "white"
        bx.scatter([h for h, _ in seeds], [f for _, f in seeds], s=70, color=colour, alpha=0.45, linewidths=0,
                   zorder=2, clip_on=False)
        mh, mf = st.mean(h for h, _ in seeds), st.mean(f for _, f in seeds)
        bx.scatter([mh], [mf], s=260, facecolor=face, edgecolor="white" if agent else colour,
                   linewidths=2.5 if agent else 3, zorder=3, clip_on=False)
        below = key == "gptq-llm"  # its neighbour, data-chosen + agent, sits just to its left
        bx.annotate(f"{mf:.2f}", (mh, mf), xytext=(0, -18) if below else (-16, 0), textcoords="offset points",
                    va="top" if below else "center", ha="center" if below else "right", fontsize=20, color=INK)
        handles.append(Line2D([], [], color=colour, linewidth=3.5, linestyle=ls, marker="o", markersize=13,
                              markerfacecolor=face, markeredgecolor=colour, markeredgewidth=2.5, label=label))

    ax.axhline(favourite, color=FAV, linewidth=2.5, linestyle=(0, (1, 2.5)), dash_capstyle="round", zorder=1)
    fav_handle = Line2D([], [], color=FAV, linewidth=2.5, linestyle=(0, (1, 2.5)), label="always the user's favourite tag")

    ax.set_xlim(0, budget / 1e3)
    if not autoscale:
        ax.set_ylim(0.08, 0.20)
        ax.yaxis.set_major_locator(MultipleLocator(0.04))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}"))
    ax.xaxis.set_major_locator(MultipleLocator(25))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "0" if v == 0 else f"{v:.0f}K"))
    ax.set_xlabel("On-device evaluations")
    ax.set_ylabel("LaMP-2 test macro-F1")
    ax.set_title("(c) Macro-F1 during training", loc="left", fontsize=22, color=INK, pad=14)

    bx.set_xlim(left=0)
    if not autoscale:
        bx.set_xlim(right=0.8)
        bx.xaxis.set_major_locator(MultipleLocator(0.2))
    bx.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "0" if v == 0 else f"{v:.1f}"))
    bx.set_xlabel("Hours for 100K evaluations")
    bx.set_title("(d) Final macro-F1 vs. time", loc="left", fontsize=22, color=INK, pad=14)

    # Two legend columns, filled column by column: plain QES on the left; the agent arms and the favourite-tag line on the right.
    order = [handles[0], handles[1], handles[2], handles[3], handles[4], fav_handle]
    fig.legend(handles=order, loc="lower center", ncol=2, frameon=False, fontsize=20,
               bbox_to_anchor=(0.5, 0.97), handlelength=2.6, columnspacing=2.4)
    fig.savefig(dst, bbox_inches="tight", pad_inches=0.05)
    print(f"wrote {dst}  (favourite tag {favourite:.3f})")


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    args = [a for a in sys.argv[1:] if a != "--autoscale"]
    main(args[0] if args else here / "lamp.json", args[1] if len(args) > 1 else here / "lamp.png",
         autoscale="--autoscale" in sys.argv[1:])
