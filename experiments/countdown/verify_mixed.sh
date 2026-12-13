#!/usr/bin/env bash
# Replay a finished mixed-bit run and check each recorded weight checksum. Save the trained weights as
# bf16, then load them in a fresh vLLM instance and score the 1,500 shared Countdown test problems.
#
#   experiments/countdown/verify_mixed.sh CHECKPOINT RUN_DIR OUT_DIR   (relative paths are taken from the repository root)
#
# Writes OUT_DIR/model (the trained bf16 checkpoint) and OUT_DIR/eval.json.
set -euo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd)
ckpt=$1 run=$2 out=$3
export PYTHONPATH=$R/src TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$R"
if [ -d "$out" ] && [ -n "$(ls -A "$out")" ]; then
  echo "$out is not empty: choose a new output folder, so the score cannot come from an earlier run" >&2
  exit 1
fi
python experiments/countdown/export_mixed_run.py "$ckpt" "$run" "$out/model"
python quant/eval_bf16.py "$out/model" "$out/eval.json"
