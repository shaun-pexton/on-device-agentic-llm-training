#!/usr/bin/env python
"""Check that channel reads from the GPU match the corresponding weights in the GPTQ checkpoint.

vLLM repacks GPTQ layers for Marlin at load time, and agentzo maps (output, input) channels to Marlin positions
in closed form (src/agentzo/backends/marlin_layout.py). With the checkpoint loaded through the training backend,
every quantized layer's code windows and scales, read through the runtime, must match the checkpoint's safetensors,
and a perturbation focused on some channels must change only those channels.

    python scripts/check_marlin_layout.py --model Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4
"""
import argparse
import json
import random
import sys
from pathlib import Path

import torch

FUSED = {"qkv_proj": ("q_proj", "k_proj", "v_proj"), "gate_up_proj": ("gate_proj", "up_proj")}


def checkpoint_tensors(model: str) -> dict:
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file

    path = Path(model) if Path(model).is_dir() else Path(snapshot_download(model, allow_patterns=["*.safetensors", "*.json"]))
    tensors = {}
    for f in sorted(path.glob("*.safetensors")):
        tensors.update(load_file(str(f)))
    config = json.loads((path / "config.json").read_text()).get("quantization_config", {})
    return tensors, config


def gptq_codes(qweight: torch.Tensor, bits: int) -> torch.Tensor:
    """GPTQ checkpoint qweight [K / pack, N] -> codes [K, N]."""
    pack = 32 // bits
    fields = [(qweight >> (bits * i)) & ((1 << bits) - 1) for i in range(pack)]
    return torch.stack(fields, dim=1).reshape(qweight.shape[0] * pack, qweight.shape[1])


def checkpoint_layer(tensors: dict, name: str, bits: int):
    """[outputs, inputs] codes and [outputs, groups] scales of a vLLM layer, from the checkpoint."""
    prefix, last = name.rsplit(".", 1)
    parts = [f"{prefix}.{p}" for p in FUSED.get(last, (last,))]
    codes = torch.cat([gptq_codes(tensors[f"{p}.qweight"], bits) for p in parts], dim=1).t()
    scales = torch.cat([tensors[f"{p}.scales"] for p in parts], dim=1).t().float()
    return codes, scales


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4")
    parser.add_argument("--windows", type=int, default=8, help="random windows checked per layer")
    parser.add_argument("--max-seqs", type=int, default=None,
                        help="vLLM's concurrent sequences; pass 256 on GPUs of 70 GiB or more (H100/H200, RTX PRO "
                             "6000), where vLLM's default of 1,024 does not fit the 5 GiB budget's sampler warm-up")
    args = parser.parse_args()

    from agentzo.backends.vllm_int4 import VLLMInt4Backend

    tensors, qconfig = checkpoint_tensors(args.model)
    print("checkpoint quantization:", {k: qconfig.get(k) for k in ("bits", "group_size", "desc_act", "sym")})
    backend = VLLMInt4Backend(args.model, max_num_seqs=args.max_seqs)
    engine = backend.engine
    rng = random.Random(0)
    failures, checked = [], 0
    for group in engine("info"):
        name, (n_out, n_in), bits = group["name"], group["shape"], group["bits"]
        codes, scales = checkpoint_layer(tensors, name, bits)
        if list(codes.shape) != [n_out, n_in]:
            failures.append(f"{name}: shape {list(codes.shape)} in the checkpoint, {[n_out, n_in]} on the GPU")
            continue
        windows = [((0, 1), (0, min(n_in, 4096))), ((n_out - 1, n_out), (max(0, n_in - 4096), n_in))]
        for _ in range(args.windows):
            r0, c0 = rng.randrange(n_out - 31), rng.randrange(n_in - 63)
            windows.append(((r0, r0 + 32), (c0, c0 + 64)))
        for rows, cols in windows:
            got = torch.tensor(engine("read", group=name, rows=list(rows), cols=list(cols)))
            want = codes[rows[0]:rows[1], cols[0]:cols[1]]
            if not torch.equal(got, want.to(got.dtype)):
                failures.append(f"{name} codes {rows} {cols}: {int((got != want).sum())} of {want.numel()} differ")
            s = engine("read_scales", group=name, rows=list(rows), cols=list(cols))
            g0 = s["first_group"]
            want_s = scales[rows[0]:rows[1], g0:g0 + len(s["scales"][0])]
            if not torch.allclose(torch.tensor(s["scales"]), want_s, rtol=1e-3):
                failures.append(f"{name} scales {rows} {cols} differ")
            checked += 1

        # A perturbation focused on 32 output channels and 64 inputs changes nothing outside them.
        r0, c0 = rng.randrange(n_out - 31), rng.randrange(n_in - 63)
        focus = {"rows": [[r0, r0 + 32]], "cols": [[c0, c0 + 64]]}
        inside = ([r0, r0 + 32], [c0, c0 + 64])
        outside = ([r0, r0 + 32], [(c0 + 64) % (n_in - 64), (c0 + 64) % (n_in - 64) + 64]) \
            if n_in >= 192 else None
        before_in = torch.tensor(engine("read", group=name, rows=inside[0], cols=inside[1]))
        before_out = torch.tensor(engine("read", group=name, rows=outside[0], cols=outside[1])) if outside else None
        engine("perturb", seed=1234, sigma=2.0, active=[name], plan={name: focus})
        after_in = torch.tensor(engine("read", group=name, rows=inside[0], cols=inside[1]))
        after_out = torch.tensor(engine("read", group=name, rows=outside[0], cols=outside[1])) if outside else None
        engine("restore")
        if torch.equal(before_in, after_in):
            failures.append(f"{name}: a focused perturbation at sigma 2 changed none of the focused weights")
        overlap = outside and not (outside[1][1] <= c0 or outside[1][0] >= c0 + 64)
        if outside and not overlap and not torch.equal(before_out, after_out):
            failures.append(f"{name}: a focused perturbation changed weights outside its focus")

    print(f"checked {checked} windows over {len(engine('info'))} layers")
    if failures:
        print("FAILED:\n  " + "\n  ".join(failures[:30]))
        sys.exit(1)
    print("layout check passed: channel reads, scales and focused perturbations match the checkpoint")


if __name__ == "__main__":
    main()
