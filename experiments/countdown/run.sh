#!/usr/bin/env bash
# One Countdown run with the settings of the reported results.
#
#   WORK=/path/to/work experiments/countdown/run.sh ARM CHECKPOINT SEED [MORE AGENTZO ARGS...]
#
#   ARM         none_<name> for plain QES, agent_<name> for the LLM agent (e.g. agent_planA); the run directory is
#               $WORK/countdown/<ARM>_s<SEED>
#   CHECKPOINT  a GPTQ-Int4 model (Hugging Face id or directory) or a mixed-bit directory with azo_quant.json
#   SEED        the reported runs use 0, 1 and 2
#
# Each run has 1M evaluations, a test report every 50k, and 200 validation problems. The agent is Claude Opus 5.5 through
# Claude Code at high effort, with a turn every 20k evaluations, 50 decisions and 150k tokens per turn. Its task
# facts (facts_planA.txt for planA, facts_base.txt otherwise) quote plain QES's speed on an H200; re-measure on other
# hardware. Agent runs need a Claude subscription sign-in: CLAUDE_CODE_OAUTH_TOKEN (from `claude setup-token`) or
# AGENTZO_CLAUDE_TOKEN_FILES; set AGENTZO_CLAUDE_BIN if `claude` is not on PATH.
# --budget-gb 20 is for throughput: the cap sizes vLLM's inference cache, and so how many examples it batches, but
# not the optimizer's allocations, which every run measures (over_base_alloc_gib). The simulated phone's default
# is 5 GiB.
#
# Run one per GPU (CUDA_VISIBLE_DEVICES); each GPU gets its own vLLM compile cache under $WORK/vllm-cache.
# The same command resumes an interrupted run on the same kind of GPU; a finished run directory gets a DONE file.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$here/../.." && pwd)
WORK=${WORK:?set WORK to a work directory}
arm=$1 ckpt=$2 seed=$3
shift 3
run=$WORK/countdown/${arm}_s$seed
[ -f "$run/DONE" ] && { echo "$run is done"; exit 0; }
mkdir -p "$WORK/countdown"
export PYTHONPATH=$R/src TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-$WORK/vllm-cache/gpu${CUDA_VISIBLE_DEVICES:-0}}  # one per GPU

args=(countdown --model "$ckpt" --seed "$seed" --phase zero --budget-gb 20 --max-seqs 256 --val-n 200
      --iters 100000 --max-evals 1000000 --report-every 5 --report-split test --run-dir "$run")
[ -f "$ckpt/azo_quant.json" ] && args+=(--headroom-gb 4)  # the mixed-bit backend keeps a byte per weight for codes

case $arm in
  agent_*)
    facts=$here/facts_base.txt
    [[ $arm == *planA* ]] && facts=$here/facts_planA.txt
    unset ANTHROPIC_API_KEY  # it would take precedence over the subscription sign-in
    export CLAUDE_CONFIG_DIR=${CLAUDE_CONFIG_DIR:-$WORK/claude/${arm}_s$seed}  # one Claude Code home per run
    mkdir -p "$CLAUDE_CONFIG_DIR"
    args+=(--agent llm --agent-provider claude-code --agent-model claude-opus-5-5 --agent-effort high
           --agent-every 2 --agent-decisions 50 --agent-total-tokens 0 --agent-turn-tokens 150000
           --agent-task-facts "$(cat "$facts")") ;;
  none_*) args+=(--agent none) ;;
  *) echo "ARM must start with none_ or agent_" >&2; exit 2 ;;
esac

cd "$R"
if [ -f "$run/journal.jsonl" ]; then
  python -m agentzo "${args[@]}" "$@" --resume
else
  python -m agentzo "${args[@]}" "$@"
fi
rc=$?
[ $rc = 0 ] && touch "$run/DONE"
exit $rc
