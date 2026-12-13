"""Convert between quantize.py's codes/scales and a standard GPTQ checkpoint.

  python quant/gptq_format.py export <quant dir> <out dir>    write a checkpoint vLLM (and agentzo) can load
  python quant/gptq_format.py import <hf id or dir> <quant dir>  read a GPTQ checkpoint into codes/scales

The format is that of Qwen's GPTQ-Int4 files: AutoGPTQ v1, symmetric, zero point 8 stored as 7 (v1 stores zero - 1),
qweight [in/8, out] with 8 codes per int32 along the input. Export packs 4-bit codes only; mixed-bit models go
through export_bf16.py.
"""
import glob
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

STOCK = "Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int4"
BASE = "Qwen/Qwen2.5-1.5B-Instruct"
GROUP = 128


def snapshot(repo):
    from huggingface_hub import snapshot_download
    return Path(repo) if Path(repo).exists() else Path(snapshot_download(repo))


def pack(codes):  # codes [out, in] uint8 -> qweight [in/8, out] int32
    c = codes.to(torch.int64).T.contiguous()  # [in, out]
    c = c.reshape(c.shape[0] // 8, 8, c.shape[1])
    q = torch.zeros(c.shape[0], c.shape[2], dtype=torch.int64)
    for k in range(8):
        q |= c[:, k] << (4 * k)
    return (q - ((q >> 31) << 32)).to(torch.int32)


def unpack(qweight):  # [in/8, out] int32 -> codes [out, in] uint8
    q = qweight.to(torch.int64) & 0xFFFFFFFF
    parts = [(q >> (4 * k)) & 15 for k in range(8)]
    c = torch.stack(parts, 1).reshape(q.shape[0] * 8, q.shape[1])
    return c.T.contiguous().to(torch.uint8)


def export(qdir, out):
    blob = torch.load(Path(qdir) / "quant.pt", map_location="cpu", weights_only=False)
    base = snapshot(BASE)
    stock = snapshot(STOCK)
    tensors = {}
    for f in sorted(glob.glob(str(base / "*.safetensors"))):
        with safe_open(f, "pt") as s:
            for k in s.keys():
                lin = k.rsplit(".", 1)[0]
                if lin in blob["q"] and k.endswith(".weight"):
                    continue
                tensors[k] = s.get_tensor(k)
    for k, v in blob["fp"].items():
        if k in tensors:
            tensors[k] = v
    tensors = {k: v.to(torch.float16) for k, v in tensors.items() if k != "lm_head.weight"}
    for name, e in blob["q"].items():
        rows, cols = e["codes"].shape
        tensors[f"{name}.qweight"] = pack(e["codes"])
        tensors[f"{name}.scales"] = e["scales"].T.contiguous().to(torch.float16)
        tensors[f"{name}.qzeros"] = _qzeros(cols // GROUP, rows)
        tensors[f"{name}.g_idx"] = torch.arange(cols, dtype=torch.int32) // GROUP
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out / "model.safetensors"), metadata={"format": "pt"})
    for f in ("generation_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
        shutil.copy(stock / f, out / f)
    # quant/lamp/build.sh uses config.json to recognize a completed export.
    shutil.copy(stock / "config.json", out / "config.json.tmp")
    (out / "config.json.tmp").replace(out / "config.json")
    print("exported", out, len(tensors), "tensors")


def _qzeros(n_groups, rows):  # every zero point 8, stored as 7, 8 per int32 along the output dim
    z = torch.full((n_groups, rows // 8), 0, dtype=torch.int64)
    for k in range(8):
        z |= 7 << (4 * k)
    return (z - ((z >> 31) << 32)).to(torch.int32)


def import_(repo, qdir):
    path = snapshot(repo)
    q, fp = {}, {}
    with safe_open(str(path / "model.safetensors"), "pt") as s:
        keys = list(s.keys())
        for k in keys:
            if k.endswith(".qweight"):
                name = k[: -len(".qweight")]
                qz = s.get_tensor(f"{name}.qzeros").to(torch.int64) & 0xFFFFFFFF
                assert int(torch.unique(torch.stack([(qz >> (4 * i)) & 15 for i in range(8)])).numel()) == 1
                q[name] = {"codes": unpack(s.get_tensor(k)), "scales": s.get_tensor(f"{name}.scales").T.contiguous()}
    with safe_open(str(next(iter(glob.glob(str(snapshot(BASE) / "*.safetensors"))))), "pt") as b, \
            safe_open(str(path / "model.safetensors"), "pt") as s:
        for k in s.keys():
            if k.split(".")[-1] in ("qweight", "qzeros", "scales", "g_idx"):
                continue
            v = s.get_tensor(k).to(torch.bfloat16)
            if k in b.keys() and not torch.equal(b.get_tensor(k), v):
                fp[k] = v
    Path(qdir).mkdir(parents=True, exist_ok=True)
    torch.save({"meta": {"imported": repo}, "q": q, "fp": fp, "perm_resid": None}, Path(qdir) / "quant.pt")
    print("imported", repo, len(q), "linears,", len(fp), "float params differ from the bf16 base")


if __name__ == "__main__":
    cmd, src, dst = sys.argv[1:4]
    export(src, dst) if cmd == "export" else import_(src, dst)
