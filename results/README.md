# Results

The Countdown and LaMP-2 experiments use Qwen2.5-1.5B-Instruct.

| File | What |
|---|---|
| `countdown.json` | Per Countdown arm and run: test accuracy every 50k evaluations, available hours, agent tokens and turns, and the final report. Uses the schema written by `experiments/countdown/compare.py --shared`; the mixed-bit plain-QES correction is described below. |
| `countdown_mixed_qes.csv` | Author-supplied corrected mixed-bit plain-QES accuracies for seeds 0-2, with the reported mean and sample s.d.; all accuracy columns are percentages. |
| `lamp.json` | Per LaMP-2 arm: macro-F1 and tag accuracy curves (mean and s.d. over seeds), and per user and seed the final metrics, hours, agent turns and optimizer memory (written by `experiments/lamp/lamp_figures.py`) |
| `lamp_baseline.json` | Always answering each user's favourite training tag: accuracy and macro-F1 per user |
| `plot_countdown.py`, `plot_lamp.py`, `plot_allocation.py` | Draw `countdown.png`, `lamp.png` and `allocation.png` (`python results/plot_countdown.py`, and so on) |

The allocation figure reads `quant/planA/alloc.json`, the Countdown allocation.

## Countdown

Each run had a cap of 1M evaluations. The table gives each seed's last reported test accuracy on
the same 1,500 held-out Countdown problems (problem 700 onward). Hours include optimizer steps and
agent turns on an H200. Public GPTQ plain QES seed 0 ends at 900k evaluations, and public GPTQ agent
seed 2 ends at 802k. Their final scores and times come from those reports; plots carry the last
accuracy forward when no later report is available.

| Arm | Checkpoint | Optimizer | Seed 0 | Seed 1 | Seed 2 | Mean ± s.d. | Hours (per seed) |
|---|---|---|---|---|---|---|---|
| `none_stock` | public GPTQ-Int4 | plain QES | 13.00% | 15.00% | 12.07% | 13.36 ± 1.50% | 9.6 / 9.7 / 9.8 |
| `none_gptq` | our GPTQ | plain QES | 0.33% | 0.00% | 0.07% | 0.13 ± 0.18% | 9.4 / 8.8 / 10.0 |
| `none_planA` | mixed-bit (planA) | plain QES | 12.27% | 15.27% | 12.80% | 13.44 ± 1.60% | 3.57 / 2.29 / 2.10 |
| `agent_stock` | public GPTQ-Int4 | agent | 14.27% | 15.80% | 13.73% | 14.60 ± 1.07% | 9.3 / 10.3 / 9.7 |
| `agent_gptq` | our GPTQ | agent | 10.20% | 8.00% | 1.07% | 6.42 ± 4.77% | 7.9 / 5.1 / 8.4 |
| `agent_planA` | mixed-bit (planA) | agent | 17.67% | 13.93% | 15.60% | **15.73 ± 1.87%** | 3.1 / 2.7 / 5.5 |

### Corrected mixed-bit plain-QES results

The author supplied corrected results for `none_planA` on 2026-12-13. The 21 reports at 50k-evaluation
intervals are preserved in [countdown_mixed_qes.csv](countdown_mixed_qes.csv). These replace that arm's
accuracy curves and final reports in `countdown.json`; the other five arms are unchanged. Each CSV
accuracy uniquely identifies an integer correct-answer count out of 1,500 test problems. The JSON
stores that count divided by 1,500 so that averaging the rounded per-seed percentages does not change
the reported means or sample standard deviations.

The supplied final GPU times for seeds 0-2 are 3.57 / 2.29 / 2.10 h. Intermediate timings and final
generation lengths were not supplied, so the corrected runs' `hours` maps contain only evaluation 0
and the final report, and `tokens_per_eval_last` is `null`. The old runs' intermediate timings and
generation lengths are not retained. The supplied aggregate GPU time is 2.66 h; averaging the rounded
per-seed times gives 2.65 h. Both round to 2.7 h in the main results table. The figure averages the
available per-seed times.

With the correction, mixed-bit plain QES finishes near public GPTQ's plain-QES mean accuracy
(13.44% versus 13.36%) in less GPU time (2.7 versus 9.7 h). Mixed-bit with the agent has the highest
final mean accuracy (15.73%) and takes 3.8 h. Its first 10% crossings occur at 300k / 200k / 150k
evaluations, against 700k / 500k / 650k for plain QES. These first crossings average about 217k and
617k evaluations, respectively; they do not establish a sustained accuracy level.

### Evaluation notes

- **Independent check.** We rebuilt each `agent_planA` run from its journal, verified each recorded
  weight checksum and saved the trained weights as bf16 for scoring on a fresh vLLM load
  (`experiments/countdown/verify_mixed.sh`).
  We checked the three `agent_planA` models in the table above on the original 1,800 test problems.
  Their totals were within seven correct answers of the original reports. The verification script
  now scores the 1,500 test problems used in the report and poster.
- **Test reporting.** We evaluate the same test problems every 50k evaluations. Choosing the highest
  of these scores would favor unusually good reports, so the tables use the final report from each
  run.

## Why mixed precision?

- **Choosing 6 bits.** We trained the full model with plain QES and scored the mean log probability per
  token of the reference equation on 400 held-out Countdown problems. Averaged over iterations 40–80
  and three training seeds, rewards were **−0.236** for the best 4-bit setting (NF4), **−0.200** for
  5-bit GPTQ, **−0.184** for 6-bit GPTQ, and **−0.185** for 8-bit GPTQ. Higher is better. In this
  sweep, 6 and 8 bits gave nearly identical rewards.
- **Answer format before training.** With greedy decoding, **1,075 of 1,800 Countdown responses
  (59.72%)** earned positive reward on the Fisher-guided mixed-bit checkpoint, measured on the original
  1,800-problem test split. The evaluator reports this fraction as `format_frac`. The scorer gives
  partial credit for a recognized `<think>` or `<answer>` tag pair, so the reported 60% includes partial matches. [Evaluation code](../quant/eval_bf16.py)
- **Making weights easier to read.** Folding each input channel's root-mean-square activation into its
  weights raised the Spearman correlation between the stored scale and the measured effect of a
  one-code step from **0.11 to 0.29**. QES training reward did not improve with folding.

## LaMP-2

For each of five users in the LaMP-2 time-split dev set, each run had a budget of 100k evaluations.
The table gives each user's final test macro-F1 for seed 0 / seed 1. The public GPTQ baseline
(`stock-none`) uses seed 0. The report and poster average the five users within each seed, then average the
seed means for each arm. In `lamp.json`, `accuracy` is the fraction of test movies for which the
most likely of the 15 tags matches the user's tag. The runtime records this as `choice_accuracy`.

| User | Test size | Favourite tag | `stock-none` | `gptq-none` | `planA-none` | `gptq-llm` | `planA-llm` |
|---|---|---|---|---|---|---|---|
| 81253 | 36 | 0.052 | 0.176 | 0.222 / 0.243 | 0.226 / 0.213 | 0.269 / 0.212 | 0.287 / 0.218 |
| 81305 | 182 | 0.143 | 0.037 | 0.110 / 0.106 | 0.141 / 0.264 | 0.160 / 0.157 | 0.192 / 0.145 |
| 81399 | 31 | 0.061 | 0.182 | 0.189 / 0.180 | 0.115 / 0.078 | 0.229 / 0.264 | 0.215 / 0.193 |
| 81554 | 79 | 0.143 | 0.003 | 0.049 / 0.069 | 0.106 / 0.094 | 0.115 / 0.108 | 0.107 / 0.106 |
| 81723 | 33 | 0.054 | 0.085 | 0.126 / 0.114 | 0.149 / 0.155 | 0.098 / 0.093 | 0.143 / 0.159 |

Notes:

- **Small test sets.** Three of the five users have only 31–36 test examples each. We use the mean
  over users for comparisons because differences of a few hundredths in an individual user's
  macro-F1 are hard to interpret.
- **Optimizer memory** is `over_base_alloc_gib`, the optimizer's allocations above the loaded model,
  averaged over runs.
