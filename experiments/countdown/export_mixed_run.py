"""Rebuild a finished mixed-bit agentzo run and save its trained weights as a plain bf16 HF checkpoint, so an
independent script (quant/eval_bf16.py) can score it on a fresh vLLM load.

  python experiments/countdown/export_mixed_run.py CKPT_DIR RUN_DIR OUT_DIR

CKPT_DIR is the run's model (bf16 export plus azo_quant.json). The script replays the run's journal with
agentzo's QES optimizer on the mixed-bit backend and checks each recorded weight checksum. It splits the
trained codes from vLLM's fused groups into the HF linear layers, dequantizes them and writes the updated
weights to a copy of CKPT_DIR at OUT_DIR.
"""
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

FUSED = {"qkv_proj": ("q_proj", "k_proj", "v_proj"), "gate_up_proj": ("gate_proj", "up_proj"),
         "o_proj": ("o_proj",), "down_proj": ("down_proj",)}


def grab(worker):
    w = getattr(worker, "worker", worker)  # vLLM passes its WorkerWrapperBase; the extension lives on .worker
    store = w.__dict__["_azo_engine"].store
    return {n: (c.cpu(), store.bits(n)) for n, c in store.codes.items()}


def main():
    ckpt, run, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    spec = json.loads((ckpt / "azo_quant.json").read_text())
    os.environ["AZO_MIXED_QUANT"] = spec["quant"]
    import torch
    from safetensors.torch import load_file, save_file
    from agentzo.backends.vllm_int4 import VLLMInt4Backend
    from agentzo.backends.vllm_mixed import dequant
    from agentzo.journal import Journal, replay

    backend = VLLMInt4Backend(str(ckpt), budget_bytes=20 * 2**30, es_headroom_bytes=4 * 2**30, max_num_seqs=256,
                              worker_extension_cls="agentzo.backends.vllm_mixed.AzoMixedWorkerExtension")
    info = replay(Journal.load(run / "journal.jsonl"), backend.engine)
    print("replayed", json.dumps(info, default=str), flush=True)
    if not info.get("verified"):
        raise SystemExit("no fingerprint verified")
    codes = backend.llm.collective_rpc(grab)[0]
    blob = torch.load(Path(spec["quant"]) / "quant.pt", map_location="cpu", weights_only=False)["q"]
    out.mkdir(parents=True, exist_ok=True)
    for f in ckpt.iterdir():
        if f.name != "model.safetensors":
            shutil.copy(f, out / f.name)
    weights = load_file(str(ckpt / "model.safetensors"))
    changed = 0
    for name, (c, bits) in codes.items():
        prefix, _, leaf = name.rpartition(".")
        row = 0
        for part in FUSED[leaf]:
            e = blob[f"{prefix}.{part}"]
            n = e["codes"].shape[0]
            new = c[row:row + n]
            row += n
            changed += int((new != e["codes"].to(new.dtype)).sum())
            weights[f"{prefix}.{part}.weight"] = dequant(new, e["scales"], bits).contiguous()
        assert row == c.shape[0], name
    save_file(weights, str(out / "model.safetensors"), metadata={"format": "pt"})
    (out / "export.json").write_text(json.dumps({"ckpt": str(ckpt), "run": str(run), "replay": info,
                                                 "codes_changed": changed}, default=str))
    print("saved", out, "codes changed vs base:", changed, flush=True)


if __name__ == "__main__":
    main()
