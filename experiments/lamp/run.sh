#!/usr/bin/env bash
# One LaMP-2 run with the settings of the reported results.
#
#   WORK=/path/to/work experiments/lamp/run.sh ARM USER SEED
#
#   ARM   stock-none, gptq-none, gptq-llm, planA-none or planA-llm (checkpoint-optimizer)
#   USER  a LaMP-2 entry id; the reported runs use 81305 81554 81253 81723 81399 (runs.txt lists them)
#   SEED  the reported runs use 0 and 1 (stock-none: 0)
#
# Checkpoints: stock is Qwen's GPTQ-Int4 file; gptq and planA come from quant/lamp/build.sh with OUT=$WORK/lampq.
# Data: scripts/fetch_lamp.sh. Run directories go to $WORK/lamp/<ARM>-u<USER>-s<SEED>.
#
# Each run has 100k evaluations and a test report every 20k. Each population member scores 80 training records
# per user, so one plain-QES iteration is 4,000 evaluations for every user. The agent is Claude Opus 5.5 through
# Claude Code at high effort, with a turn every iteration (4,000 evaluations), 50 decisions and 150k tokens per turn.
# See experiments/countdown/run.sh for the sign-in.
# --budget-gb 20 is for throughput: the cap sizes vLLM's inference cache, and so how many examples it batches, but
# not the optimizer's allocations, which every run measures (over_base_alloc_gib). The simulated phone's default
# is 5 GiB.
# Run one per GPU (CUDA_VISIBLE_DEVICES). The same command resumes an interrupted run.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$here/../.." && pwd)
WORK=${WORK:?set WORK to a work directory}
arm=$1 user=$2 seed=$3
L=${LAMP_DIR:-$R/data/lamp_time/LaMP_2}
run=$WORK/lamp/$arm-u$user-s$seed
mkdir -p "$WORK/lamp"
export PYTHONPATH=$R/src TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-$WORK/vllm-cache/gpu${CUDA_VISIBLE_DEVICES:-0}}  # one per GPU

case ${arm%-*} in
  stock) model_args=(--model Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int4) ;;
  gptq) model_args=(--model "$WORK/lampq/ckpt/gptq") ;;
  planA) model_args=(--model "$WORK/lampq/ckpt/planA_lamp" --headroom-gb 4) ;;
  *) echo "unknown arm $arm" >&2; exit 2 ;;
esac
case ${arm##*-} in
  none) agent=(--agent none) ;;
  llm)
    unset ANTHROPIC_API_KEY
    export CLAUDE_CONFIG_DIR=${CLAUDE_CONFIG_DIR:-$WORK/claude/lamp-$arm-u$user-s$seed}
    mkdir -p "$CLAUDE_CONFIG_DIR"
    agent=(--agent llm --agent-provider claude-code --agent-model claude-opus-5-5 --agent-effort high
           --agent-every 1 --agent-decisions 50 --agent-total-tokens 0 --agent-turn-tokens 150000
           --agent-task-facts "$(cat "$here/facts_${arm%-llm}.txt")") ;;
  *) echo "unknown arm $arm" >&2; exit 2 ;;
esac

cd "$R"
if [ -s "$run/journal.jsonl" ]; then
  python -m agentzo lamp --resume --run-dir "$run" --max-evals 100000
else
  python -m agentzo lamp "${model_args[@]}" --budget-gb 20 --max-seqs 256 --phase zero --seed "$seed" \
    --train-batch 80 --lamp-questions "$L/dev_questions.json" --lamp-outputs "$L/dev_outputs.json" --lamp-user "$user" \
    --iters 100000 --max-evals 100000 --report-every 5 --report-split test "${agent[@]}" --run-dir "$run"
fi
