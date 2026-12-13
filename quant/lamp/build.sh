#!/usr/bin/env bash
# Build the two quantized checkpoints of the LaMP-2 experiments.
#
#   OUT=/path/to/work/lampq C4=/path/to/c4-train.00000-of-01024.json.gz EVAL_USERS=<entry ids> quant/lamp/build.sh
#
#   ckpt/gptq        our GPTQ: 4 bits everywhere, C4 calibration, in the standard GPTQ-Int4 format (served by Marlin)
#   ckpt/planA_lamp  planA's 6/3/4-bit allocation with the Fisher measured on LaMP-2 records of users who are not
#                    evaluated (lamp/samples.py excludes EVAL_USERS), served by the mixed-bit backend
# EVAL_USERS is the comma-separated list of LaMP entry ids of the evaluated users (experiments/README.md).
# Each step except azo_quant.py is skipped when its output exists.
set -euo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd)
PY=${PY:-$R/.venv/bin/python}
OUT=${OUT:?set OUT}; C4=${C4:?set C4 to the C4 calibration shard}; EVAL_USERS=${EVAL_USERS:?set EVAL_USERS}
QUESTIONS=${QUESTIONS:-$R/data/lamp_time/LaMP_2/dev_questions.json}
export PYTHONPATH=$R/src TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=$OUT/planA_lamp Q=$R/quant
mkdir -p "$OUT"/{q,ckpt} "$P"
cd "$R"

# our GPTQ, 4 bits everywhere
[ -f "$OUT/q/gptq/quant.pt" ] || "$PY" "$Q/quantize.py" --method gptq --seed 0 --c4 "$C4" --out "$OUT/q/gptq"
[ -f "$OUT/ckpt/gptq/config.json" ] || "$PY" "$Q/gptq_format.py" export "$OUT/q/gptq" "$OUT/ckpt/gptq"

# planA, with the Fisher of the LaMP-2 tag likelihood on other users' records
"$PY" "$Q/lamp/samples.py" "$QUESTIONS" "$EVAL_USERS" "$P/samples.pt" 1600 20
"$PY" "$Q/planA/fisher.py" "$P/samples.pt" "$P/fisher.json" 8
[ -f "$P/alloc.json" ] || "$PY" "$Q/planA/alloc.py" "$P/fisher.json" "$P/alloc.json" 0.15
BM=$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["bits_map"])' "$P/alloc.json")
[ -f "$OUT/q/planA_lamp/quant.pt" ] || "$PY" "$Q/quantize.py" --method gptq --seed 0 --c4 "$C4" --bits-map "$BM" --out "$OUT/q/planA_lamp"
[ -f "$OUT/ckpt/planA_lamp/export.json" ] || "$PY" "$Q/export_bf16.py" "$OUT/q/planA_lamp" "$OUT/ckpt/planA_lamp"
"$PY" "$Q/planA/azo_quant.py" "$P/alloc.json" "$OUT/q/planA_lamp" "$OUT/ckpt/planA_lamp/azo_quant.json"
