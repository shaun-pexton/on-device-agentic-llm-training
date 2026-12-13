#!/usr/bin/env python
"""Check, on the GPU, an agent-written program on the real (Marlin) layout.

1. perturb() draws in [outputs, inputs] order: a program that perturbs one output channel must move codes of
   that channel only, read back through the runtime's channel addressing.
2. A short run with a committed program (select, schedule with noise params, a sparse perturb, shape) trains.
   The commands below then replay and resume its run directory, checking the weights against the journal's recorded checksums.

    python scripts/check_program_gpu.py --model Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4 --run-dir runs/program-check
    python -m agentzo countdown --replay runs/program-check --report-n 16
    python -m agentzo countdown --resume --run-dir runs/program-check --iters 4
"""
import argparse
import sys
from dataclasses import replace

import torch

ONE_ROW = """
import torch
def perturb(group, shape, sigma, gen, params):
    out = torch.zeros(shape, device=gen.device)
    out[params["row"]] = 3.0
    return out + 0 * torch.rand(shape, generator=gen, device=gen.device)
"""

PROGRAM = """
import torch
def select(ctx):
    rows = sorted(ctx["problems"], key=lambda r: (r["seen"], r["i"]))
    return [r["i"] for r in rows[:8]]
def schedule(ctx):
    return {"sigma": 1.0, "alpha": 0.5, "noise": {"density": 0.05}}
def perturb(group, shape, sigma, gen, params):
    keep = torch.rand(shape, generator=gen, device=gen.device) < params["density"]
    signs = torch.randint(0, 2, shape, generator=gen, device=gen.device) * 2 - 1
    return keep * signs * 1.5
def shape(diffs, ctx):
    return [float(d > 0) - float(d < 0) for d in diffs]
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4")
    parser.add_argument("--run-dir", default="runs/program-check")
    args = parser.parse_args()

    from agentzo import Runtime
    from agentzo.backends.vllm_int4 import VLLMInt4Backend
    from agentzo.runtime import ESConfig
    from agentzo.tasks.countdown import CountdownTask

    backend = VLLMInt4Backend(args.model, max_tokens=128)
    engine = backend.engine
    groups = [g for g in engine("info") if len(g["shape"]) == 2]
    name, (out_size, in_size) = groups[-1]["name"], groups[-1]["shape"]

    # 1. one output channel, in channel order, on the Marlin layout
    pid = engine("load_program", source=ONE_ROW)["id"]
    row, cols = out_size // 3, [0, min(in_size, 1024)]  # 3 rows x 1024: within one read (4096 codes)
    before = torch.tensor(engine("read", group=name, rows=[row - 1, row + 2], cols=cols))
    engine("perturb", seed=7, sigma=1.0, active=[name], noise={"program": pid, "params": {"row": row}})
    after = torch.tensor(engine("read", group=name, rows=[row - 1, row + 2], cols=cols))
    engine("restore")
    moved = (after != before)
    print(f"{name}: row {row} moved {int(moved[1].sum())} of {moved.shape[1]} codes; rows beside it moved "
          f"{int(moved[0].sum())} and {int(moved[2].sum())}")
    if not moved[1].any() or moved[0].any() or moved[2].any():
        sys.exit("FAIL: perturb() did not land on the output channel it drew")
    check = engine("check_noise", noise={"program": pid, "params": {"row": row}}, groups=[name])
    print("check_noise:", check)

    # 2. a short run with a committed program, left for --replay and --resume
    task = CountdownTask(backend.tokenizer)
    cfg = replace(ESConfig(), population=4, train_batch=8, active=(name, groups[-2]["name"]))
    rt = Runtime(backend, task, cfg, run_dir=args.run_dir, overwrite=True, fp_every=1,
                 meta={"task": "countdown", "agent": "none", "model": args.model,
                       "settings": {"model": args.model, "max_tokens": 128, "report_n": 16}})
    rt.es_step()
    result = rt.call("configure", {"optimizer": {"program": PROGRAM}, "why": "GPU check"})
    print("configure:", {k: result.get(k) for k in ("ok", "error", "program")})
    if not result["ok"] or not rt.call("commit")["ok"]:
        sys.exit("FAIL: the program was refused")
    for _ in range(2):
        rec = rt.es_step()
        print(f"it {rec['it']}: problems {rec['problems']['i']}, program {rec.get('program')}, "
              f"changed {rec['changed_frac']:.2e}")
        if rec.get("program", {}).get("errors"):
            sys.exit("FAIL: the program raised during the run")
    es = [r for r in rt.journal.records if r["k"] == "es"]
    assert "noise" not in es[0] and all(r.get("noise") for r in es[1:]), "noise not journaled"
    rt.finish()
    print("program check passed; now replay and resume it with the CLI")


if __name__ == "__main__":
    main()
