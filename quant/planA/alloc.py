"""Choose the bits of every unit (vLLM weight group) from the Fisher densities (fisher.py).

  python quant/planA/alloc.py FISHER.json OUT.json [FRAC6]

Units are vLLM's fused linears (qkv, o, gate_up, down per layer: 112), as vLLM needs one bit width per fused linear.
The densest units (reward gradient concentrated) get 6 bits and are the ones trained first, added densest first while
they fit in FRAC6 (default 0.15) of the weights. The sparsest, about twice as many weights, get 3 bits to pay for them;
any 3-bit overshoot buys further 6-bit units, so the 6-bit share can slightly exceed FRAC6. The average over all
linear weights is at most 4.0. OUT.json holds the bits per unit and the matching --bits-map for quantize.py.
"""
import json
import os
import sys

UNITS = {"self_attn.qkv_proj": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
         "self_attn.o_proj": ("self_attn.o_proj",),
         "mlp.gate_up_proj": ("mlp.gate_proj", "mlp.up_proj"),
         "mlp.down_proj": ("mlp.down_proj",)}


def main():
    src, out = sys.argv[1], sys.argv[2]
    frac6 = float(sys.argv[3]) if len(sys.argv) > 3 else 0.15
    mods = json.load(open(src))["modules"]
    layers = sorted({int(n.split(".")[2]) for n in mods})
    units = {}
    for li in layers:
        for u, parts in UNITS.items():
            names = [f"model.layers.{li}.{p}" for p in parts]
            f = sum(mods[n]["fisher"] for n in names)
            k = sum(mods[n]["numel"] for n in names)
            units[f"model.layers.{li}.{u}"] = {"hf": names, "numel": k, "density": f / k, "fisher": f}
    W = sum(u["numel"] for u in units.values())
    desc = sorted(units, key=lambda n: -units[n]["density"])
    bits = {n: 4 for n in units}
    w6 = 0
    for n in desc:  # densest first, up to FRAC6 of the weights
        if w6 + units[n]["numel"] <= frac6 * W:
            bits[n] = 6
            w6 += units[n]["numel"]
    w3 = 0
    for n in reversed(desc):  # sparsest first, until they pay for the 6-bit units (2 x their weights)
        if w3 >= 2 * w6:
            break
        if bits[n] == 4:
            bits[n] = 3
            w3 += units[n]["numel"]
    for n in desc:  # spend any overshoot on more 6-bit units, densest first, if they fit
        if bits[n] == 4 and 2 * (w6 + units[n]["numel"]) <= w3:
            bits[n] = 6
            w6 += units[n]["numel"]
    avg = sum(bits[n] * units[n]["numel"] for n in units) / W
    assert avg <= 4.0 + 1e-12, avg
    bits_map = ",".join(f"{h}={bits[n]}" for n in desc if bits[n] != 4 for h in units[n]["hf"])
    rank = {n: i for i, n in enumerate(desc)}
    res = {"frac6_target": frac6, "avg_bits": avg, "w6_frac": w6 / W, "w3_frac": w3 / W, "total_weights": W,
           "bits": bits, "bits_map": bits_map,
           "units": {n: {"bits": bits[n], "density": units[n]["density"], "numel": units[n]["numel"],
                         "rank": rank[n]} for n in units}}
    with open(out + ".tmp", "w") as f:
        json.dump(res, f, indent=1)
    os.replace(out + ".tmp", out)
    by = {}
    for n, b in bits.items():
        li, typ = int(n.split(".")[2]), n.split(".", 3)[3]
        by.setdefault((b, typ), []).append(li)
    for (b, typ), ls in sorted(by.items()):
        print(f"{b} bits  {typ:20s} {len(ls):2d} layers: {sorted(ls)}")
    print(f"avg bits {avg:.6f}  6-bit {w6 / W:.4f}  3-bit {w3 / W:.4f}")


if __name__ == "__main__":
    main()
