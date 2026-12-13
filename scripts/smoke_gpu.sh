#!/usr/bin/env bash
# Run on any new GPU machine and after changes to the QES optimizer, the weight stores or the GPU backend.
# Takes several minutes on one GPU; each step covers something the CPU tests cannot.
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=${MODEL:-Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4}
RUN=${RUN:-runs/smoke}
# 256 is vLLM's default on an A100; its default of 1,024 on larger GPUs (H100, H200) does not fit the 5 GiB budget.
SEQS=${MAX_SEQS:-256}

echo "== 1/7 CPU tests (optimizer parity with the original QES implementation, runtime, journal)"
python -m pytest -q

echo "== 2/7 base model only: loads through vLLM, generates, scores, reads peak memory"
echo "   check the vLLM log for 'Using MarlinLinearKernel'; any other kernel is refused"
python -m agentzo countdown --model "$MODEL" --max-seqs "$SEQS" --iters 0 --report-n 64

echo "== 3/7 two tiny ES iterations: perturb, restore and update through the worker extension"
python -m agentzo countdown --model "$MODEL" --max-seqs "$SEQS" --iters 2 --population 4 --train-batch 16 --report-n 64 \
    --run-dir "$RUN" --overwrite

echo "== 4/7 rebuild the trained weights from the base checkpoint and the journal"
python -m agentzo countdown --replay "$RUN" --report-n 64
echo "   expect '2 iteration(s), 2 fingerprint(s) verified': the weights are identical. The accuracy line"
echo "   should be close to step 3's 'trained' line but need not be equal, because batched GPU generation"
echo "   is not bit-for-bit repeatable."

echo "== 5/7 an agent (the block bandit) for three iterations, then resume the same run for a fourth"
python -m agentzo countdown --model "$MODEL" --max-seqs "$SEQS" --iters 3 --population 4 --train-batch 16 --report-n 64 \
    --agent bandit --agent-every 1 --run-dir "$RUN-agent" --overwrite
python -m agentzo countdown --resume --run-dir "$RUN-agent" --iters 4

LAMP=${LAMP:-data/lamp_time/LaMP_2}
if [ -s "$LAMP/dev_questions.json" ]; then
  echo "== 6/7 likelihood scoring on one LaMP user (base model only, then two iterations)"
  python -m agentzo lamp --model "$MODEL" --max-seqs "$SEQS" --lamp-questions "$LAMP/dev_questions.json" \
      --lamp-outputs "$LAMP/dev_outputs.json" --iters 2 --population 4 --train-batch 16 --report-split test
else
  echo "== 6/7 skipped: no LaMP data in $LAMP (scripts/fetch_lamp.sh downloads 43 MB)"
fi
echo "== 7/7 weights addressed by channel are the checkpoint's (codes, scales, a focused perturbation)"
python scripts/check_marlin_layout.py --model "$MODEL" --max-seqs "$SEQS"
echo "smoke test passed"
