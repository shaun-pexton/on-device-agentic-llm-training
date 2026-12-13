#!/usr/bin/env bash
# Build the planA checkpoint for Countdown: Fisher-guided 6/3/4-bit allocation, 4.0 bits per weight on average.
#
#   OUT=/path/to/work C4=/path/to/c4-train.00000-of-01024.json.gz quant/planA/build.sh
#
# 1. sample the bf16 model's correct solutions to Countdown training problems (gen.py)
# 2. empirical Fisher per linear from those solutions (fisher.py)
# 3. 6 bits for the densest groups (about 15% of weights), 3 bits for the sparsest, 4 elsewhere (alloc.py)
# 4. GPTQ with that bit map, export as bf16 plus azo_quant.json (quantize.py, export_bf16.py, azo_quant.py)
# 5. base test accuracy (eval_bf16.py)
# Each step except the quick alloc.py and azo_quant.py is skipped when its output exists. Built on one H200.
set -euo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd)
PY=${PY:-$R/.venv/bin/python}
OUT=${OUT:?set OUT to a work directory}; C4=${C4:?set C4 to the C4 calibration shard}
export PYTHONPATH=$R/src TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=$OUT/planA Q=$R/quant
mkdir -p "$P"
cd "$R"

"$PY" "$Q/planA/gen.py" "$P/samples.pt" 200
"$PY" "$Q/planA/fisher.py" "$P/samples.pt" "$P/fisher.json" 8
"$PY" "$Q/planA/alloc.py" "$P/fisher.json" "$P/alloc.json" 0.15
BM=$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["bits_map"])' "$P/alloc.json")
[ -f "$OUT/q/planA/quant.pt" ] || "$PY" "$Q/quantize.py" --method gptq --seed 0 --c4 "$C4" --bits-map "$BM" --out "$OUT/q/planA"
[ -f "$OUT/ckpt/planA/export.json" ] || "$PY" "$Q/export_bf16.py" "$OUT/q/planA" "$OUT/ckpt/planA"
"$PY" "$Q/planA/azo_quant.py" "$P/alloc.json" "$OUT/q/planA" "$OUT/ckpt/planA/azo_quant.json"
"$PY" "$Q/eval_bf16.py" "$OUT/ckpt/planA" "$OUT/eval/planA_base.json"
