"""Save a quantized model (quantize.py output) as a plain bf16 Hugging Face checkpoint.

  python quant/export_bf16.py QUANT_DIR OUT_DIR

The export stores dequantized bf16 weights, so a compatible inference engine can load the checkpoint
regardless of the original code widths. The mixed-bit backend (agentzo.backends.vllm_mixed) serves this
checkpoint and reads the codes from QUANT_DIR.
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "quant"))
sys.path.insert(0, str(REPO / "src"))

from hfbackend import HFQuantBackend  # noqa: E402


def main():
    quant, out = sys.argv[1], Path(sys.argv[2])
    if (out / "export.json").exists():
        print("exists:", out)
        return
    backend = HFQuantBackend(quant, batch_size=64)
    out.mkdir(parents=True, exist_ok=True)
    backend.model.save_pretrained(out, safe_serialization=True)
    backend.tokenizer.save_pretrained(out)
    (out / "export.json").write_text(json.dumps({"quant": quant}))
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()
