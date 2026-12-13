# Experiments

## Running the full comparison

From the repository root, run `scripts/reproduce.sh paper /path/to/work` on a Linux machine
with an NVIDIA GPU (A100 or H100/H200), a compatible CUDA driver, uv, git, curl and Claude Code.
The published timings are for an H200. Agent runs use Claude Opus 5.5 through a Claude subscription.
Run `claude setup-token` on a machine with a browser and set `CLAUDE_CODE_OAUTH_TOKEN` in the
environment, or set `AGENTZO_CLAUDE_TOKEN_FILES` to the absolute paths of token files separated by colons.

The command fetches the pinned QES implementation, the C4 calibration shard and the LaMP-2 time-split
dev data. Model loading downloads the public Qwen checkpoints. To reuse local data, set `C4` to
the calibration shard and `LAMP_DIR` to the directory containing `dev_questions.json` and
`dev_outputs.json`. You can select a GPU with `CUDA_VISIBLE_DEVICES`.

The script runs each of the six Countdown arms with seeds 0–2. On LaMP-2 it runs all five users
with seed 0 for public GPTQ with plain QES, and seeds 0 and 1 for the other four arms.
It reads the arm, user and seed lists from the released JSON and scores the new runs using the
same aggregation scripts as the published results. The two summaries and three main figures go
in `/path/to/work/paper/results/`. The run directories and checkpoints sit alongside `results/`.
Repeat the command after an interruption. To train a second set of runs, choose another work directory.

The commands below show how to run individual configurations with `scripts/setup_gpu_env.sh`
and its activated virtual environment.

## Countdown

```bash
export WORK=/path/to/work C4=/path/to/c4-train.00000-of-01024.json.gz
OUT="$WORK" quant/planA/build.sh                                    # planA checkpoint (see quant/README.md)
python quant/quantize.py --method gptq --seed 0 --c4 "$C4" --out "$WORK/q/gptq"    # our GPTQ, 4 bits
python quant/gptq_format.py export "$WORK/q/gptq" "$WORK/ckpt/gptq"

# Commands for seed 0. Set CUDA_VISIBLE_DEVICES to the GPU assigned to each run.
CUDA_VISIBLE_DEVICES=0 experiments/countdown/run.sh none_stock  Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int4 0
CUDA_VISIBLE_DEVICES=1 experiments/countdown/run.sh agent_stock Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int4 0
CUDA_VISIBLE_DEVICES=2 experiments/countdown/run.sh none_gptq   "$WORK/ckpt/gptq" 0
CUDA_VISIBLE_DEVICES=3 experiments/countdown/run.sh agent_gptq  "$WORK/ckpt/gptq" 0
CUDA_VISIBLE_DEVICES=4 experiments/countdown/run.sh none_planA  "$WORK/ckpt/planA" 0
CUDA_VISIBLE_DEVICES=5 experiments/countdown/run.sh agent_planA "$WORK/ckpt/planA" 0
# ... and the same for seeds 1 and 2

python experiments/countdown/compare.py --root "$WORK/countdown" --shared --json "$WORK/countdown.json"
python results/plot_countdown.py "$WORK/countdown.json" "$WORK/countdown.png"
```

A Countdown run takes 2–10 hours on an H200. To resume an interrupted run, repeat the command on the
same kind of GPU so the journal reproduces the same weights. The agent's `facts_*.txt` files give
plain QES throughput on an H200. Update them with a new measurement when using other hardware.

| File | What |
|---|---|
| `run.sh` | One run: `run.sh ARM CHECKPOINT SEED`. `none_*` arms are plain QES, `agent_*` arms the LLM agent. |
| `facts_base.txt`, `facts_planA.txt` | Task facts given to the agent: hardware speed, and for planA the bit allocation. |
| `compare.py` | Per-arm accuracy at equal evaluations from the run directories; `--shared` scores on the last 1,500 test problems. |
| `export_mixed_run.py`, `verify_mixed.sh` | Rebuild a finished mixed-bit run from its journal and score it independently. |

The reported runs reserved 200 problems for validation (`--val-n 200`), leaving 1,800 for testing.
Runs with the current default reserve 500 for validation. We report scores on the last 1,500 test
problems, which both splits share.

## LaMP-2

```bash
scripts/fetch_lamp.sh                                             # LaMP-2 time-split dev set (43 MB)
export WORK=/path/to/work C4=/path/to/c4-train.00000-of-01024.json.gz
OUT="$WORK/lampq" EVAL_USERS=81305,81554,81253,81723,81399 quant/lamp/build.sh

# One user on the mixed-bit checkpoint with the agent
experiments/lamp/run.sh planA-llm 81305 0

# Summarize this user's completed run and draw the diagnostic figures.
python experiments/lamp/lamp_figures.py "$WORK/lamp" "$WORK/lamp-summary"
```

A run takes 10–35 minutes on an H200. The users are the five longest distinct histories in the
dev set. Every run uses 80 training records per population member, so one plain-QES iteration is
4,000 evaluations for every user and all runs share one evaluation axis.

| File | What |
|---|---|
| `run.sh` | One run: `run.sh ARM USER SEED`, with ARM one of `stock-none`, `gptq-none`, `gptq-llm`, `planA-none`, `planA-llm`. |
| `runs.txt` | The 45 published runs (arm, user, seed), as in [results/lamp.json](../results/lamp.json). |
| `facts_gptq.txt`, `facts_planA.txt` | Task facts given to the agent. |
| `lamp_figures.py` | Summarises finished runs into `table.json` (per arm and user: final metrics, hours, tokens, turns, memory) and draws diagnostic figures, including always answering the favourite tag. |
