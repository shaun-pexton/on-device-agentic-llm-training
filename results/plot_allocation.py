"""Bits per weight group in the planA (data-chosen mixed-bit) checkpoint: one cell per vLLM weight group
(4 per layer x 28 layers), coloured by bit width.

  python results/plot_allocation.py [quant/planA/alloc.json] [OUT.png|OUT.pdf]
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

# Diverging around the standard 4 bits: fewer bits cool, more bits warm.
COLOURS = {3: "#519ced", 4: "#dcdcdc", 6: "#A31F34"}
ROWS = [("self_attn.qkv_proj", "Attention q, k, v"), ("self_attn.o_proj", "Attention output"),
        ("mlp.gate_up_proj", "MLP gate, up"), ("mlp.down_proj", "MLP down")]
INK, INK2 = "#40464C", "#666666"
# Cells are taller than wide (no equal aspect), to keep the figure short.
FIGSIZE, FONT = (14.3, 3.8), 23

plt.rcParams.update({
    "font.family": "cmss10", "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
    "font.size": FONT, "text.color": INK, "xtick.color": INK2, "ytick.color": INK,
    "xtick.labelsize": FONT, "ytick.labelsize": FONT, "pdf.fonttype": 42,
})


def main(src, dst):
    alloc = json.loads(Path(src).read_text())
    bits = alloc["bits"]
    layers = sorted({int(n.split(".")[2]) for n in bits})
    levels = sorted(COLOURS)
    grid = [[levels.index(bits[f"model.layers.{li}.{key}"]) for li in layers] for key, _ in ROWS]

    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.pcolormesh(grid, cmap=ListedColormap([COLOURS[b] for b in levels]), vmin=-0.5,
                  vmax=len(levels) - 0.5, edgecolors="white", linewidth=3)
    ax.invert_yaxis()
    ax.set_yticks([i + 0.5 for i in range(len(ROWS))], [label for _, label in ROWS])
    ticks = [li for li in layers if li % 3 == 0]
    ax.set_xticks([layers.index(li) + 0.5 for li in ticks], [str(li) for li in ticks])
    ax.set_xlabel("Transformer layer", fontsize=FONT, color=INK)
    ax.tick_params(length=0, pad=6)
    for side in ax.spines.values():
        side.set_visible(False)

    share = {3: alloc["w3_frac"], 6: alloc["w6_frac"]}
    share[4] = 1 - share[3] - share[6]
    names = {3: "3 bits", 4: "4 bits", 6: "6 bits (trained)"}
    handles = [Patch(facecolor=COLOURS[b], edgecolor="none", label=f"{names[b]}: {share[b]:.0%} of weights")
               for b in (6, 4, 3)]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False,
              fontsize=FONT, handlelength=1.4, handleheight=1.0, columnspacing=2.0)
    fig.savefig(dst, bbox_inches="tight", pad_inches=0.05)
    print(f"wrote {dst} (average {alloc['avg_bits']:.3f} bits)")


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    main(sys.argv[1] if len(sys.argv) > 1 else here.parent / "quant" / "planA" / "alloc.json",
         sys.argv[2] if len(sys.argv) > 2 else here / "allocation.png")
