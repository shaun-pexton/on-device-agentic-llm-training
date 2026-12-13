"""Write azo_quant.json, which makes agentzo load a checkpoint through the mixed-bit backend.

  python quant/planA/azo_quant.py ALLOC_JSON QUANT_DIR OUT_JSON

Besides the path to the codes, it sets the starting search: only the 6-bit groups are active, with sigma and alpha
multiplied by 16. A 6-bit code step is about a quarter of a 4-bit one, and at QES's small sigma the code noise is
mostly 0 or +-1 with a variance proportional to sigma, so x16 makes the perturbations and the updates about 4 times
larger in code units: the weights move about as far as on the 4-bit grid. Scale rules are first-match and limited
to 32, so a kind of linear whose groups are mostly 6-bit gets one rule for the whole kind, preceded by x1 rules for
its other groups.
"""
import json
import sys

KINDS = ("self_attn.qkv_proj", "self_attn.o_proj", "mlp.gate_up_proj", "mlp.down_proj")


def main():
    alloc_path, quant_dir, out = sys.argv[1:4]
    alloc = json.load(open(alloc_path))
    six = [n for n, b in alloc["bits"].items() if b == 6]
    rules = []
    for kind in KINDS:
        units = {n: b for n, b in alloc["bits"].items() if n.endswith(kind)}
        hi = [n for n, b in units.items() if b == 6]
        if len(hi) > len(units) / 2:
            rules += [{"match": n, "sigma": 1, "alpha": 1} for n, b in units.items() if b != 6]
            rules.append({"match": "*." + kind.split(".")[1], "sigma": 16, "alpha": 16})
        else:
            rules += [{"match": n, "sigma": 16, "alpha": 16} for n in hi]
    assert len(rules) <= 32, len(rules)
    json.dump({"quant": quant_dir, "active": six, "scale": rules, "bits": alloc["bits"]}, open(out, "w"), indent=1)
    print(f"{out}: {len(six)} active groups, {alloc.get('avg_bits', '?')} bits on average")


if __name__ == "__main__":
    main()
