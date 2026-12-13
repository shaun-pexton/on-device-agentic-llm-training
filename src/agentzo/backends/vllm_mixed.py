"""Mixed-bit checkpoints (any bit width per layer, e.g. 3/4/6) on vLLM.

Marlin runs only 4- and 8-bit GPTQ weights, so a mixed-bit model is served as a plain bf16 model (its dequantized
weights, exported by quant/export_bf16.py). The integer codes and fp16 scales live next to it on the GPU, one
tensor each per vLLM linear (qkv_proj, o_proj, gate_up_proj, down_proj: the same 112 groups as the Marlin path).
Every write of codes rebuilds that linear's bf16 weight as (code - 2^(bits-1)) * scale, exactly what the phone
dequantizes. Codes and scales are in checkpoint order ([outputs, inputs] and [outputs, inputs/128]), so channel
addressing is the identity.

The model directory carries azo_quant.json: {"quant": dir with quant.pt, "active": [...], "scale": [...]}.
The vLLM worker runs in the training process and reads the quantization path from AZO_MIXED_QUANT.
"""
from __future__ import annotations

import os
from pathlib import Path

import torch

from ..qes import QESEngine
from ..upstream import add_qes_to_path

add_qes_to_path()
from utils_int4.worker_extn_full_precision import BaseESExtension  # noqa: E402  (original QES implementation)

GROUP = 128
FUSED = {"qkv_proj": ("q_proj", "k_proj", "v_proj"), "gate_up_proj": ("gate_proj", "up_proj"),
         "o_proj": ("o_proj",), "down_proj": ("down_proj",)}


def dequant(codes: torch.Tensor, scales: torch.Tensor, bits: int) -> torch.Tensor:
    zero = float(1 << (bits - 1))
    return ((codes.float() - zero) * scales.float().repeat_interleave(GROUP, 1)).to(torch.bfloat16)


class MixedCodeStore:
    layout = "matrix"

    def __init__(self, model: torch.nn.Module, quant_dir: str):
        blob = torch.load(Path(quant_dir) / "quant.pt", map_location="cpu", weights_only=False)
        q = blob["q"]
        self.linears, self.codes, self.sc, self._bits = {}, {}, {}, {}
        for name, mod in model.named_modules():
            prefix, _, leaf = name.rpartition(".")
            if leaf not in FUSED or not hasattr(mod, "weight"):
                continue
            parts = [q[f"{prefix}.{p}"] for p in FUSED[leaf]]
            bits = {int(e.get("bits", 4)) for e in parts}
            if len(bits) != 1:
                raise ValueError(f"{name}: its parts have different bit widths {sorted(bits)}; vLLM fuses them")
            dev = mod.weight.device
            codes = torch.cat([e["codes"] for e in parts], 0).to(dev, torch.uint8)
            scales = torch.cat([e["scales"] for e in parts], 0).to(dev, torch.float16)
            if tuple(mod.weight.shape) != tuple(codes.shape):
                raise ValueError(f"{name}: weight {tuple(mod.weight.shape)} vs codes {tuple(codes.shape)}")
            b = bits.pop()
            # The served weights must equal the dequantized codes, or training would start from another model.
            if not torch.equal(mod.weight.data, dequant(codes, scales, b)):
                diff = float((mod.weight.data.float() - dequant(codes, scales, b).float()).abs().max())
                raise ValueError(f"{name}: the checkpoint's weights differ from its codes (max {diff:.3g})")
            self.linears[name], self.codes[name], self.sc[name], self._bits[name] = mod, codes, scales, b
        if not self.codes:
            raise ValueError("no linears found in the model")

    def _refresh(self, name):
        self.linears[name].weight.data.copy_(dequant(self.codes[name], self.sc[name], self._bits[name]))

    def names(self):
        return list(self.codes)

    def shape(self, name):
        return list(self.codes[name].shape)

    def index(self, name, rows, cols):
        t = self.codes[name]
        return torch.arange(t.numel(), device=t.device).view(t.shape)[rows[0]:rows[1], cols[0]:cols[1]]

    def mask(self, name, row_mask, col_mask):
        t = self.codes[name]
        out = torch.ones(t.shape, dtype=torch.bool, device=t.device)
        if row_mask is not None:
            out &= row_mask.to(t.device)[:, None]
        if col_mask is not None:
            out &= col_mask.to(t.device)[None, :]
        return out

    def scales(self, name):
        return self.sc[name].float()

    def extra_stats(self, name):
        flat = self.sc[name].reshape(-1).abs().float()
        median = float(flat.median())
        if median <= 0:
            return {}
        return {"scale_median": median, "scale_spread": float(flat.max()) / median,
                "scale_outlier_frac": float((flat > 3 * median).sum()) / flat.numel()}

    def bits(self, name):
        return self._bits[name]

    def read(self, name):
        return self.codes[name]

    def write(self, name, codes):
        self.codes[name].copy_(codes.to(self.codes[name].dtype))
        self._refresh(name)

    def snapshot(self, name):
        return self.codes[name].clone()

    def load(self, name, snap):
        self.codes[name].copy_(snap)
        self._refresh(name)


class AzoMixedWorkerExtension(BaseESExtension):
    def azo_call(self, method: str, kwargs: dict):
        engine = self.__dict__.get("_azo_engine")
        if engine is None:
            store = MixedCodeStore(self.model_runner.model, os.environ["AZO_MIXED_QUANT"])
            engine = self.__dict__["_azo_engine"] = QESEngine(store)
        return getattr(engine, method)(**kwargs)

    def azo_memory(self, reset: bool = False):
        if reset:
            torch.cuda.reset_peak_memory_stats()
        return (torch.cuda.memory_reserved(), torch.cuda.max_memory_reserved(),
                torch.cuda.memory_allocated(), torch.cuda.max_memory_allocated())
