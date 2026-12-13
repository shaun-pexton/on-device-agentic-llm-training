# Design

How agentzo simulates on-device training, what the agent can do, and how runs are recorded. The
[README](../README.md) gives the motivation and the results.

- [The simulated phone](#the-simulated-phone)
- [The five operations](#the-five-operations), [the search](#the-search), [agent-written programs](#agent-written-programs)
- [Run directories and the journal](#run-directories-and-the-journal)
- [Agents](#agents), [the LLM agent](#the-llm-agent)
- [Comparing runs](#comparing-runs)
- [Tasks](#tasks)
- [Differences from the original QES implementation](#differences-from-the-original-qes-implementation)

## The simulated phone

A `Runtime` owns one quantized model, runs the forward-only optimizer on it, limits memory, counts
every forward evaluation and exposes five operations to the agent. One vLLM engine stands in for
one phone: population members are scored one after another, with one set of weights loaded at a
time.

**Memory.** The simulated phone defaults to a 5 GiB budget. `--budget-gb` caps torch's allocator,
and vLLM gets the budget minus `--headroom-gb`.
`peak_gib` records the peak GPU memory reserved by torch. We estimate phone memory as the packed
model size plus the optimizer's peak live tensor allocations above the loaded model
(`over_base_alloc_gib`). An ES step that would exceed the budget raises `MemoryBudgetExceeded`
before its update. The runtime refuses and rolls back an agent operation that would exceed the
budget. Restore copies are kept only for the groups being perturbed, so training fewer groups
uses less memory.

**Evaluations.** Every example scored is counted under who asked for it: `evals_es` (the optimizer),
`evals_agent` (the agent's `evaluate` calls and its validation checks) and `report` (test reports,
not charged). A run never exceeds `--max-evals`. `metrics.jsonl` records per step the time spent in
forward passes (`score_s`), perturbing and restoring (`perturb_s`) and the update (`update_s`).

**Weight layout.** Marlin is the GPU kernel vLLM uses to multiply activations by the model's 4-bit
weights. At load time, vLLM repacks the GPTQ weights for Marlin, so the 4-bit fields are no longer
in the checkpoint's `[in, out]` order. ES noise does not care and runs in Marlin order. Everything
addressed by channel (`inspect codes`, `edit`, `focus`) goes through `backends/marlin_layout.py`,
which maps (output, input) to the Marlin position in closed form. `scripts/check_marlin_layout.py`
compares reads, scales and a focused perturbation with the checkpoint itself. Group names are vLLM's
fused modules: `qkv_proj` (q, k, v) and `gate_up_proj` (gate, up), concatenated along the outputs.

**Kernel.** On Hopper GPUs (H100, H200) vLLM 0.11.0 prefers its Machete kernel, which packs weights
differently from the Marlin layout QES's arithmetic assumes. agentzo disables Machete and refuses to
start on any kernel other than Marlin. On GPUs of 70 GiB or more other than the A100, vLLM defaults
to 1,024 concurrent sequences, which does not fit a 5 GiB budget. Pass `--max-seqs 256` there.

**Mixed-bit checkpoints.** Marlin runs only 4 and 8 bits. A model directory with `azo_quant.json`
(written by `quant/planA/azo_quant.py`) is served by `backends/vllm_mixed.py` as dequantized bf16
weights, with the integer codes and scales kept beside them; every code write rebuilds that linear's
weights. On a phone the codes are the model; the bf16 copy is the simulation's. `azo_quant.json` can
also set the starting search (`active`, `scale`), which applies to every arm.

**Reproducibility across GPUs.** torch draws seeded noise with kernels sized by the GPU's SM count,
and two cards sold as the same model can differ (128 and 94 SMs on one machine). A journal therefore
replays exactly only on the kind of GPU it ran on; it records the device, and `--replay` and
`--resume` refuse another. vLLM's compile cache is keyed without the SM count too, so give each GPU
its own `VLLM_CACHE_ROOT`.

## The five operations

The agent gets one function, `api(operation, arguments) -> result`, with JSON in and out. A bad
request comes back as `{"ok": false, "error": ...}` and changes nothing. Any call may carry `why`, a
one-sentence reason that is logged with the call and journaled with what it commits.

| Operation | Arguments | Effect |
|---|---|---|
| `inspect` | `what`: `run`, `groups`, `trajectory`, `failures`, `config`, `changes`, `problems`, `codes` (`group`, `rows`, `cols`), `optimizer` (`group`, ...) | Read-only and free. `groups`: per-group shapes, code histograms, saturation, quantization scales. `codes`: up to 4,096 codes with their scales. `optimizer`: see [the LLM agent](#the-llm-agent). |
| `configure` | `optimizer`: `sigma`, `alpha`, `population`, `active` (globs), `train_batch`, the search settings below, `wake`, `program`; `edit`: `group`, `rows`, `cols`, `values` or `delta` | Takes effect at once but stays pending. |
| `evaluate` | `split` (`train` or `val`), `n` | Scores the current weights on the first `n` problems of the split, charged to the agent. Reports problems `gained` and `lost` against the previous call. |
| `commit` | | Makes pending changes permanent and journals them. |
| `revert` | optional `to: "best"` | Undoes pending changes; with `to: "best"`, also returns the weights and the optimizer history to the best validation score so far. |

Limits: `sigma` in [1e-6, 8], `alpha` at most `sigma` for every group, population even and in
[4, 512], at most 32 rules per search setting. The test split is not reachable through any
operation.

### The search

Besides the active groups, sigma and alpha, the agent decides where and how the optimizer searches.
These settings are data that the on-device runtime interprets, so a phone app could run them. Each is
a list of rules; a group takes the first rule whose `match` glob fits its name.

| Setting | Example | Effect |
|---|---|---|
| `scale` | `[{"match": "*.layers.2?.mlp.*", "sigma": 2, "alpha": 2}]` | Multiplies sigma and/or alpha for those groups. |
| `focus` | `[{"match": "*.layers.27.self_attn.o_proj", "rows": [[0, 64]]}]` | Perturbs and updates only those output (`rows`) and/or input (`cols`) channels. |
| `shaping` | `"rank"` | How score differences become coefficients: `zscore` (used by Xu et al.) or centred ranks. |
| `coeff_clip` | `2.0` | Bound on the coefficients (3 in the original QES implementation). |
| `directions` | `[{"windows": [{"group": ..., "rows": [0, 16], "cols": [0, 256], "delta": 1}]}]` | Perturbations the agent designs, each scored every iteration as one more mirrored pair; a window may carry per-weight `signs`. At most 8. |

Noise for a seed is drawn for the whole group and then masked, so a weight sees the same noise
whatever the focus. Each ES step journals the per-group settings it used (`plan`), and the update
replays every step of its window with that step's settings, so a run that changes its search midway
replays exactly. With the defaults no `plan` is written and the arithmetic matches the original QES implementation.

### Agent-written programs

The agent may also commit Python (`configure {"optimizer": {"program": source}}`) that the runtime
calls between turns. In some reported runs, the agent wrote a Python `select()` function that the
simulator called before each optimizer step to choose training examples.

| Function | Returns | Used for |
|---|---|---|
| `select(ctx)` | training-problem indices | the batch every member is scored on this iteration |
| `schedule(ctx)` | settings and `noise` params | this iteration's settings, validated like a `configure` |
| `perturb(group, shape, sigma, gen, params)` | float tensor `[outputs, inputs]` | the perturbation; must draw only from the seeded `gen` |
| `shape(diffs, ctx)` | one coefficient per mirrored pair | replaces `shaping` and `coeff_clip` |
| `wake(ctx)` | a reason or `None` | an early agent turn |

`ctx` holds the run's settings and recent iterations, per-problem statistics of the training set
(never validation or test problems), the validation checks and a persistent JSON `state`. Imports are
limited to math, statistics, itertools, functools, collections, heapq, bisect, random, numpy and
torch, and there is no `open`; this prevents accidents, not attacks. A new program is dry-run at
`configure`. A host function that raises is skipped for that iteration; a `perturb()` that raises
makes the iteration be scored again with plain noise. The source is journaled, so replay reproduces
every step. A `perturb()` returning `torch.randn(shape, generator=gen, device=gen.device) * sigma`
reproduces the default noise bit for bit.

## Run directories and the journal

A run directory holds `journal.jsonl`, `metrics.jsonl`, `controller.json` (agent schedule and
state), `agent_turns.jsonl` (each LLM turn's snapshot, tool calls and note) and, while in use,
`run.lock`.

**Rebuilding the trained weights.** The journal opens with the run's settings and a checksum of
the base weights, records every ES update as (seed, coefficient) pairs and every committed edit as
the values written, and closes with an `end` record. Base checkpoint plus journal reproduces the
weights exactly; no weights are saved elsewhere. `mark` and `back` records capture the best weights
and each return to them.

- `--replay RUN_DIR` rebuilds the weights and checks each recorded weight checksum.
- `--resume --run-dir RUN_DIR` continues an interrupted run as it was started. Flags that would make
  it a different run are refused.
- On resume, the runtime checks whether another process already holds the run lock. Replacing an
  existing journal requires `--overwrite`.

## Agents

An agent is any object with `act(api, iteration)`:

```python
class MyAgent:
    def act(self, api, iteration):
        api("configure", {"optimizer": {"active": ["*.layers.2?.*"], "sigma": 0.005, "alpha": 0.00025}})
        api("commit", {})

train(runtime, iterations=300, controller=MyAgent(), agent_every=10)
```

Turns and test reports are scheduled by evaluations, in units of one iteration at the run's first
settings. An agent that makes iterations cheaper therefore gets no more turns, and no more looks at
the test set, than plain QES.

| `--agent` | Class | What it does |
|---|---|---|
| `none` | `NoAgent` | Plain QES. |
| `cosine` | `CosineSigma` | Cosine decay of sigma over the evaluation budget; alpha follows. |
| `bandit` | `BlockBandit` | Trains one group of adjacent blocks at a time (up to four groups by default). After trying each group once, the upper confidence bound (UCB) rule favors groups with larger average gains in training reward and gives a bonus to groups tried less often. |
| `llm` | `LLMAgent` | The LLM agent. |

### The LLM agent

Each turn starts a new conversation, so earlier transcripts do not accumulate in the prompt. On
resume, the runtime restores the agent's saved notes and builds the next snapshot from the run
history. Before every turn the agent's model is scored on the validation set (charged to the agent).
The agent then receives a snapshot: settings, budgets, the recent trajectory, group statistics,
validation checks with problems gained and lost, the change log (every committed change with its
reason and the checks that followed) and its own notes from earlier turns. It calls the five
operations as tools and ends with a note: what it observed, what it changed, a prediction with what
would falsify it, and why.

- **Prompt.** A fixed template (task, how the optimizer works, tools, budgets, how to read the
  snapshot, protocol) filled in with the run's facts; `--agent-task-facts` adds task-specific facts.
  The agent chooses the optimizer settings.
- **Budgets.** `--agent-turn-tokens` bounds a turn (tokens as billed, conversation re-sent each
  round trip); once it is spent the agent can still commit and write its note. `--agent-decisions N`
  allows N turns that commit a change; the agent chooses where to spend them. `--agent-total-tokens`
  caps the run.
- **Best weights.** A validation check that beats the best so far marks the weights; nothing is
  copied until a group next changes. `revert {"to": "best"}` restores the weights and the 50-step
  optimizer history.
- **What the optimizer has learned.** `inspect optimizer` replays a group's history window and
  reports, per weight, z = sum of steps / sqrt(sum of squares) (pure noise gives mean |z| 0.80), and
  the most consistently pushed channels. The agent can use this to write signed `directions`.
- **Early turns.** `wake` conditions on a run metric (e.g. reward variance at zero for 10
  iterations) call the agent before its scheduled turn.
- **What leaves the device.** The cloud agent receives settings, statistics and group names in each
  snapshot. It can request individual weight codes or up to 20 failed examples from the most recent
  evaluation. For LaMP-2, each failed example includes the last 300 characters of the prompt and the
  user's target tag.

Providers (`--agent-provider`):

| Provider | Model | Notes |
|---|---|---|
| `claude-code` | `claude-opus-5-5` | Headless Claude Code with a subscription sign-in (`claude setup-token`, then `CLAUDE_CODE_OAUTH_TOKEN`). Its own tools are off; replies follow a JSON schema. Used for every reported run. With several tokens in `AGENTZO_CLAUDE_TOKEN_FILES`, a usage limit moves the request to the next token; when all are limited, training waits for the reset (up to `AGENTZO_CLAUDE_LIMIT_WAIT_H` hours). |
| `codex` | `gpt-6-astra` | The Codex CLI with a ChatGPT sign-in; its tools are off. |
| `anthropic` | `claude-fable-5-2` | Messages API (`ANTHROPIC_API_KEY`). Tested with the network stubbed. |
| `openai` | `gpt-6-astra` | Responses API (`OPENAI_API_KEY`), stateless. Tested with the network stubbed. |

## Comparing runs

`python -m agentzo.analyze RUN_DIR...` prints one row per run and per arm: accuracy at the shared
evaluation budget (the headline), best accuracy and evaluations to a target (both optimistic, as
they are maxima over repeated looks at the test set), agent turn counts and memory.
`python -m agentzo.figures RUN_DIR... --out DIR` draws accuracy against evaluations, hours and
tokens, memory, time per 1,000 evaluations by part, and a timeline of each agent run's changes.
Hours count optimizer steps and agent turns, not test reports.

## Tasks

**Countdown** (`agentzo countdown`): uses Xu et al.'s prompt, data and reward. Both implementations train on the
first 200 problems. In agentzo, the next `--val-n` (default 500) are the agent's
validation set and the rest the test set. The reported runs used 200 validation problems and are
compared on the last 1,500 test problems (problems 700 on), which test reports' per-problem results
allow for any run.

**LaMP** (`agentzo lamp`, data from `scripts/fetch_lamp.sh`). Each entry in a questions file is one
query. Several queries can share a user's history. The runtime splits that history chronologically
into 70% training, 15% validation and 15% test, then adds the user's labelled queries to the test set.
The reward is the mean log-probability per token of the user's own label. To compute tag accuracy
and macro-F1, LaMP-2 reports score all 15 tags as continuations and predict the most likely one.
Always answering a user's favourite tag scores well on accuracy, so macro-F1 helps distinguish
learning from that shortcut.

<a id="differences-from-upstream-qes"></a>

## Differences from the original QES implementation

agentzo uses [Xu et al.'s QES implementation](https://github.com/dibbla/Quantized-Evolution-Strategies)
at the commit pinned in `src/agentzo/upstream.py`. The authors publish their code without a license,
so `scripts/fetch_upstream.sh` fetches it separately. With the same perturbation seeds and rewards,
agentzo's default optimizer produces exactly the same weight updates as the original implementation.
[Parity tests](../tests/test_upstream_parity.py)

1. **Same-shape layers get identical noise** in the original implementation because every layer uses
   the same seed. agentzo keeps this default (`--streams shared`). `--streams per_group` gives each
   layer its own stream.
2. **The update's cost grows during training.** Seed replay regenerates up to window x population
   (2,500) noise tensors per layer per update. A plot against forward passes does not show this cost.
3. **Residual replay uses the current alpha** for every past step in the original implementation. agentzo stores each
   step's alpha and active groups, since the agent changes both. With a constant alpha and every
   group active the two agree.
4. **Seeds.** The original implementation draws iteration i's seeds from `global_seed + i`, so runs with nearby seeds
   share perturbations; agentzo derives them from `(seed, iteration)`. The first step's random phase
   is seeded too (`--phase zero` removes it; the reported runs use that).
5. **Minimum population size.** With two members there is only one mirrored pair. Centering its
   reward difference gives a zero update, so agentzo requires at least four members.
6. **Restore memory.** The original implementation keeps a byte-per-weight mask per layer. agentzo keeps the packed
   4-bit codes of the active groups (half a byte per weight).
7. **Scoring.** The original scorer evaluates answers with `eval()`, so `2**3` counts as correct and a power
   tower can stall scoring. agentzo gives such answers only the format reward. This is the one place
   scoring differs.
8. **Data split.** Xu et al. evaluate on the 2,000 problems after the training set. agentzo splits
   them into validation and test (above).
