"""Empirical Fisher of the reward-relevant log-likelihood, per decoder linear, for planA's bit allocation.

  python quant/planA/fisher.py SAMPLES.pt OUT.json [PER_PROBLEM_CAP]

Each sample is a correct solution from gen.py (or a LaMP record from lamp/samples.py), at most PER_PROBLEM_CAP
(default 8) per sample id: per Countdown problem, while LaMP records have unique ids and lamp/samples.py limits
them per user. The mean NLL of its completion tokens given the prompt is back-propagated through bf16
Qwen2.5-1.5B-Instruct, and the squared gradient is summed over the weights of each of the 196 linears. On
Countdown, the log-probability gradient of a sampled correct solution contributes to the policy gradient of
accuracy. Fisher density is the mean squared gradient per weight, averaged over samples. planA uses it to rank
weight groups for bit allocation.
Output: {"meta", "modules": {linear: {"fisher" (mean over samples), "numel", "density" (fisher / numel)}}}.
"""
import json
import os
import sys
import time
from collections import defaultdict

import torch


def main():
    samples_path, out = sys.argv[1], sys.argv[2]
    cap = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    if os.path.exists(out):
        print("exists", out)
        return
    from transformers import AutoModelForCausalLM

    blob = torch.load(samples_path, weights_only=False)
    per = defaultdict(int)
    samples = []
    for s in blob["samples"]:
        if per[s["id"]] < cap:
            per[s["id"]] += 1
            samples.append(s)
    print(f"{len(samples)} samples from {len(per)} problems (cap {cap}/problem; {len(blob['samples'])} correct)",
          flush=True)
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", dtype=torch.bfloat16).cuda()
    model.eval()
    linears = {n: m for n, m in model.named_modules()
               if isinstance(m, torch.nn.Linear) and n.startswith("model.layers.")}
    assert len(linears) == 196, len(linears)
    for p in model.parameters():
        p.requires_grad_(False)
    for m in linears.values():
        m.weight.requires_grad_(True)
    fisher = {n: torch.zeros((), dtype=torch.float64, device="cuda") for n in linears}
    t0 = time.time()
    for i, s in enumerate(samples):
        ids = torch.tensor([s["prompt_ids"] + s["out_ids"]], device="cuda")
        labels = ids.clone()
        labels[:, :len(s["prompt_ids"])] = -100
        loss = model(input_ids=ids, labels=labels).loss
        loss.backward()
        with torch.no_grad():
            for n, m in linears.items():
                fisher[n] += m.weight.grad.float().pow(2).sum().double()
                m.weight.grad = None
        if i % 50 == 0:
            print(f"{i}/{len(samples)} {time.time() - t0:.0f} s loss {loss.item():.3f}", flush=True)
    res = {n: {"fisher": fisher[n].item() / len(samples), "numel": linears[n].weight.numel(),
               "density": fisher[n].item() / len(samples) / linears[n].weight.numel()} for n in linears}
    meta = {"n_samples": len(samples), "n_problems": len(per), "n_correct": len(blob["samples"]),
            "n_generated": blob["n_generated"], "per_problem_cap": cap, "seconds": round(time.time() - t0, 1)}
    with open(out + ".tmp", "w") as f:
        json.dump({"meta": meta, "modules": res}, f, indent=1)
    os.replace(out + ".tmp", out)
    print("saved", out, json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
