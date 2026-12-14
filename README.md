# Training Quantized LLMs on Mobile Phones Using Agentic Optimization

**Benjamin D. Kim**<sup>1</sup> · **Shaun Pexton**<sup>1</sup> · **Rikiya Takehi**<sup>2</sup> · **Jayden Teoh**<sup>2</sup>

<sup>1</sup>MIT RLE &nbsp;&nbsp; <sup>2</sup>MIT CSAIL

*Final project for MIT 6.5940: TinyML and Efficient Deep Learning Computing (Fall 2026).*
[Interactive demo](https://bkim34.github.io/blog/2026/agentic-optimization/)

![Training on a phone: memory, blind zeroth-order search, and agent-guided search](docs/overview.png)

Many people would like a language model tailored to the way they write and the apps they use, but
have neither the compute nor the expertise to fine-tune one. A phone can run a 4-bit language model
and holds the data that would make it personal, but training it with backpropagation is hard:
activations, gradients and optimizer state need memory beyond inference, so a model that fits on a
phone for inference may leave too little memory to train it, even with small adapters (a). Zeroth-order optimization needs
only forward passes and little more memory than inference, but it searches blindly, spends many
evaluations for little improvement, and still takes expertise to tune (b).

We combine two ideas:

1. **Agentic optimization** (c). A cloud LLM agent steers a forward-only optimizer on the device.
   It chooses which weight groups to train, adjusts step sizes, and decides when to return to the
   best model. It can also request direct weight edits, which the device applies locally. The full
   model stays on the device. The cloud agent can see training statistics, a few failed examples,
   and any individual weight values it asks to read.
2. **Quantization for training.** A 4-bit weight has only 16 values, so forward-only training moves it
   in coarse jumps. Our quantizer measures which weight groups matter most for the task (the empirical
   Fisher), using correct model-generated solutions on Countdown and recorded tags from other users on
   LaMP-2. It gives those groups 6 bits, pays for them with 3 bits where it matters least, and keeps
   4.0 bits per weight on average, so the model is no larger.

The forward-only optimizer is QES (quantized evolution strategies, [Xu et al.,
2026](https://arxiv.org/abs/2602.03120)), which perturbs the integer weights directly and moves toward
the perturbations that score better. We evaluate whether mixed-precision quantization and agentic
optimization improve task performance and reduce the evaluations needed to reach a target score,
within a phone's memory budget. We report GPU time separately from evaluation counts.

## Reproducing the results

Run either command from the repository root with [uv](https://docs.astral.sh/uv/getting-started/installation/)
installed and internet access for the initial downloads. The script sets up Python 3.11 and the
dependencies for the selected command.

| Command | What it runs | What it produces |
|---|---|---|
| `scripts/reproduce.sh quick` | Train a toy 4-bit model on CPU with the bandit controller, then replay its journal and verify the weight checksums. No GPU or agent account is needed. | A new toy run and the Countdown, LaMP-2 and bit-allocation figures, redrawn from the released data. |
| `scripts/reproduce.sh paper` | Build the checkpoints and run the main Countdown and LaMP-2 comparisons sequentially on one Linux NVIDIA GPU. The 63 published runs took about 146 H200 GPU-hours in total, excluding checkpoint construction and periodic test scoring. | Run journals and metrics, fresh Countdown and LaMP-2 result tables (JSON), and figures drawn from those runs and the rebuilt allocation. |

For `paper`, install Claude Code and provide a Claude subscription token with access to the reported agent model
(`claude-opus-5-5`). The script checks sign-in before building checkpoints and downloads the required data.
[GPU prerequisites and data options](experiments/README.md#running-the-full-comparison)

Both commands print the output directory (under `runs/reproduce/` by default). Pass a work directory as
the second argument to use another disk, for example `scripts/reproduce.sh paper /scratch/tinyml`.
Repeat the same paper command to resume on the same GPU type. New training runs can give different scores
from the published runs.

## What is in this repository

- **A simulated phone** (`src/agentzo`): a quantized model served by vLLM, the QES optimizer running
  next to the weights, a memory budget, and a count of every forward evaluation. Memory is reported
  as a phone would see it: the 4-bit model plus the optimizer's state.
- **The agent and its five operations**: `inspect` (weights, statistics, failed examples, optimizer
  history), `configure` (what to train and how, or edit weights), `evaluate`, `commit` and `revert`.
  Every change is journaled with the agent's reason, and the base checkpoint plus the journal
  reproduces the trained weights exactly.
- **The quantizer** (`quant/`): GPTQ, and the Fisher-guided mixed-bit allocation ("planA", shown in
  figures as *data-chosen mixed-bit*).
- **The experiments and their results** (`experiments/`, `results/`): Countdown and LaMP-2 with
  Qwen2.5-1.5B-Instruct.

We chose to run on GPUs rather than on phones because of the time constraints of the project
timeline: training on a phone is slow, and our comparisons needed dozens of runs of up to 1M
evaluations each. This follows prior work. MobileSpec ([Tan et al.,
2026](https://arxiv.org/abs/2611.04797)) runs its experiments on A100 GPUs with vLLM, and in its one
on-device run, on an iPhone 16 Pro, it found that the phone reproduces the server's forward
computation.

[docs/design.md](docs/design.md) describes the simulation, the operations, the agent and how runs are
recorded.

## Results

All arms are assigned the same evaluation budget for each task (one evaluation is one example scored by one
population member). The agent is Claude Opus 5.5 at high effort. Runs were made on NVIDIA H200 GPUs;
hours are optimizer steps plus agent turns.

The published runs used a 20 GiB cap (`--budget-gb 20`) for throughput. The cap sizes vLLM's inference
cache, and so how many examples it batches, but not the optimizer's allocations, which every run measures
(`over_base_alloc_gib`); phone memory is estimated from the packed model plus that measurement. A
plain-QES Countdown iteration also ran within a 5 GiB cap on an A100, where generation took 13% longer
(524 s against 462 s).

### Countdown

Arithmetic puzzles from the QES paper. Each run had a budget of 1M evaluations. We report the last
test accuracy on 1,500 held-out problems for seeds 0–2. The agent takes a turn every 20k evaluations.
Every checkpoint averages 4.0 bits per weight across its quantized linear layers. The embeddings stay in 16 bits,
as in Qwen's file.

**The agent improves early learning and final mean accuracy under the same evaluation cap.**
At 200k evaluations (one fifth of the budget), the mixed-bit model averaged **9.6%** test accuracy
with the agent versus **1.5%** with plain QES. The agent also led on the public checkpoint
(11.8% vs. 6.0%) and our GPTQ checkpoint (5.9% vs. 0.1%).

![Countdown test accuracy](results/countdown.png)

| Checkpoint | Optimizer | Start | Final test accuracy | Hours |
|---|---|---|---|---|
| public GPTQ-Int4 (Qwen) | plain QES | 3.7% | 13.4 ± 1.5% | 9.7 |
| public GPTQ-Int4 (Qwen) | agent | 3.7% | 14.6 ± 1.1% | 9.8 |
| our GPTQ, 4 bits | plain QES | 0.1% | 0.1 ± 0.2% | 9.4 |
| our GPTQ, 4 bits | agent | 0.1% | 6.4 ± 4.8% | 7.1 |
| data-chosen mixed-bit (ours) | plain QES | 0.4% | 13.4 ± 1.6% | **2.7** |
| data-chosen mixed-bit (ours) | agent | 0.4% | **15.7 ± 1.9%** | 3.8 |

Final scores use each seed's last available test report under the 1M-evaluation cap. Two public GPTQ
runs end early: plain QES seed 0 at 900k evaluations and agent seed 2 at 802k. When a run has no later
report, the training curve carries its last accuracy forward.

- **Highest final mean accuracy with the agent.** On mixed-bit, agent guidance raises final mean
  accuracy from 13.44% to 15.73%, a gain of 2.29 percentage points. The average GPU time to the final
  report increases from 2.7 to 3.8 h.
- **Less GPU time for similar final mean accuracy.** Plain QES reaches 13.44% on mixed-bit in 2.7 h,
  compared with 13.36% in 9.7 h on the public 4-bit model. Both checkpoints average 4.0 bits per weight.
- **Fewer evaluations to the target with the agent.** On mixed-bit, the three agent-guided runs
  first reach 10% accuracy at 300k / 200k / 150k evaluations, against 700k / 500k / 650k for plain QES.
  The averages of these first crossings are approximately 217k and 617k evaluations, respectively.
  These are first observed crossings, rather than a sustained accuracy level.

### LaMP-2 personalization

Movie tagging for one user at a time ([LaMP](https://lamp-benchmark.github.io/)): the model learns the
tags a user gives from that user's own history. Five users (the longest histories in the time-split
dev set), 100k evaluations per run, with an agent turn every 4,000 evaluations. The model chooses
among 15 tags. For each user, macro-F1 averages the F1 scores of tags that appear in the predictions
or the gold labels. Always answering the user's favourite tag already scores well on accuracy.

**The agent improved personalized movie tagging on LaMP-2.** At the same evaluation budget,
adding the agent raised mean test macro-F1 from **0.141 to 0.171** on our 4-bit GPTQ checkpoint
and from **0.154 to 0.176** on our mixed-bit checkpoint.

![LaMP-2 test macro-F1](results/lamp.png)

| Checkpoint | Optimizer | Test macro-F1 | Hours | Optimizer memory |
|---|---|---|---|---|
| always the user's favourite tag | | 0.090 | | |
| public GPTQ-Int4 (Qwen) | plain QES | 0.097 | 0.45 | 1.44 GiB |
| our GPTQ, 4 bits | plain QES | 0.141 ± 0.002 | 0.46 | 1.44 GiB |
| data-chosen mixed-bit (ours) | plain QES | 0.154 ± 0.009 | 0.17 | 1.01 GiB |
| our GPTQ, 4 bits | agent | 0.171 ± 0.005 | 0.56 | 1.14 GiB |
| data-chosen mixed-bit (ours) | agent | **0.176 ± 0.017** | 0.45 | 0.87 GiB |

Mean over the five users; ± is the s.d. over seeds 0 and 1 (public GPTQ with plain QES: seed 0 only).

**Mixed precision with the agent scored highest overall.** For each of the five users, both runs
outscored plain QES on the public 4-bit checkpoint. The combined setup used 40% less optimizer
memory on average (0.87 vs. 1.44 GiB).

### Where the bits go

![Bits per weight group in the mixed-bit checkpoint](results/allocation.png)

The allocation gives 6 bits mostly to attention, and 3 bits mostly to the MLPs of early and late layers.
Training starts on the 6-bit groups only, with sigma and alpha scaled to the finer grid. Before
training, 60% of the model's Countdown responses earned at least partial credit for answer format.

The results notes give the per-seed numbers, evaluation caveats, and the measurements behind
[the choice of mixed precision](results/README.md#why-mixed-precision).

## Getting started

Tests and a toy model run on a laptop (CPU):

```bash
scripts/fetch_upstream.sh            # fetch Xu et al.'s QES implementation at the commit used here (published without a license)
pip install -e ".[agent,plot,dev]"
python -m pytest -q                  # CPU tests, under a minute
python -m agentzo toy --run-dir runs/toy                    # train a toy 4-bit model
python -m agentzo toy --agent bandit --run-dir runs/toy-b   # the same, steered by a controller
python -m agentzo toy --replay runs/toy                     # rebuild the weights from the journal
```

On a Linux machine with an NVIDIA GPU (A100 or H100/H200):

```bash
scripts/setup_gpu_env.sh && source .venv/bin/activate   # Python 3.11, vLLM 0.11.0
scripts/smoke_gpu.sh                                    # load, train, replay, resume, check the weight layout
python -m agentzo countdown --model Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int4 --max-seqs 256 --iters 0   # base accuracy only
```

## Repository layout

```
src/agentzo/          the simulated phone, the optimizer, the agent, analysis
  runtime.py            memory budget, evaluation counts, the five operations
  qes.py, codes.py      QES on integer codes, matches the original QES implementation bit for bit with default settings
  journal.py, loop.py   the journal and replay; the training loop and agent schedule
  agent_llm.py          the LLM agent (provider-neutral); agent_claude_code.py and others are providers
  backends/             toy (CPU), vLLM INT4 (Marlin), vLLM mixed-bit
  tasks/                Countdown and LaMP
tests/                CPU tests, including parity with the original QES implementation
quant/                building the checkpoints
experiments/          the scripts that ran the reported experiments
results/              their numbers, figures and plotting scripts
scripts/              environment setup, data download, GPU checks
docs/design.md        how it works
```

## References

- Xu et al. Quantized evolution strategies: high-precision fine-tuning of quantized LLMs at
  low-precision cost. arXiv:2602.03120, 2026. [Code](https://github.com/dibbla/Quantized-Evolution-Strategies).
- Bai et al. Reactive optimizers. arXiv:2610.33826, 2026.
- Takehi et al. Sparks of weight-space programming: LLMs can natively read & write neural network
  weights. [Blog post](https://rikiyat.github.io/blog/weight-space-programming/), 2026.
- Frantar et al. GPTQ: accurate post-training quantization for generative pre-trained transformers.
  ICLR 2023.
- Qiu et al. Evolution strategies at scale: LLM fine-tuning beyond reinforcement learning. ICML 2026.
- Salemi et al. LaMP: when large language models meet personalization. ACL 2024.
- Tan et al. Training specialist LLMs on your phone: forward-only optimization via block-spectral
  coordinates. arXiv:2611.04797, 2026.
- Malladi et al. Fine-tuning language models with just forward passes. NeurIPS 2023.

## Citation

If you use this code, please cite:

```bibtex
@misc{kim2026agentic,
  title        = {Training Quantized {LLMs} on Mobile Phones Using Agentic Optimization},
  author       = {Kim, Benjamin D. and Pexton, Shaun and Takehi, Rikiya and Teoh, Jayden},
  year         = {2026},
  howpublished = {\url{https://github.com/shaun-pexton/on-device-agentic-llm-training}}
}
```

## License

The project's original code is available under the [MIT License](LICENSE). The Marlin layout tables in
`src/agentzo/backends/marlin_layout.py` are copied from vLLM 0.11.0 (Copyright contributors to the vLLM
project) under the [Apache License 2.0](LICENSES/vllm-Apache-2.0.txt). The original QES implementation,
model checkpoints, and datasets are obtained separately.
