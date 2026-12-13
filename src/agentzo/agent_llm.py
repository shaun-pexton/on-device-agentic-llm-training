"""The LLM agent: a cloud model that steers the on-device optimizer through the five operations.

Provider-independent: it talks to a `Conversation` (agent_anthropic.py, agent_claude_code.py, agent_openai.py,
agent_codex.py) and to the runtime's `api(operation, arguments)`. Each turn is a fresh conversation: the model gets
a snapshot of the run and its own notes, calls tools until it is done or the turn's budget is spent, and leaves a
new note. Every call carries a `why` (required for configure), which the runtime journals with what it commits.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Protocol

from .controllers import blocks
from .loop import AgentAPI
from .runtime import _brief_directions as _brief_settings


class AgentTurnError(RuntimeError):
    """The model could not be reached, refused, or replied unusably; the turn is abandoned.

    `tokens` is what the failed request was billed and `usage` its breakdown (input, cached, cache_write, output),
    where the provider reports them.
    """

    def __init__(self, message: str, tokens: int = 0, usage: dict | None = None):
        super().__init__(message)
        self.tokens = tokens
        self.usage = usage or {}


class AgentStop(RuntimeError):
    """The agent cannot take its turn and should not skip it, so the run stops.

    Raised when every subscription token is still at its usage limit after the provider's wait. The turn is
    recorded; a run resumed from its journal takes the same turn again."""


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class ToolResult:
    id: str
    content: str
    is_error: bool = False


@dataclass
class Reply:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""
    reasoning: str = ""  # the provider's summary of the model's reasoning, if it gives one
    # A closing rationale sent with the tool calls, where the provider's format allows it (the CLI providers): if
    # those calls only write notes, the turn ends with this reply instead of another request.
    closing: str = ""
    # Of input_tokens: read from the provider's prompt cache (billed at about a tenth), and written to it.
    cached_tokens: int = 0
    cache_write_tokens: int = 0


class Conversation(Protocol):
    def send(self, *, user: str | None = None, tool_results: list[ToolResult] | None = None) -> Reply: ...


class LLMClient(Protocol):
    def start(self, system: str, tools: list[dict]) -> Conversation: ...


SYSTEM_PROMPT = """\
You are tuning the optimizer of one training run: a quantized language model is being fine-tuned on a \
phone. The phone can only run forward passes, so the model is trained by evolution strategies acting \
directly on its 4-bit integer weights. You are consulted at intervals while it trains and change what the \
optimizer does through your tools, to reach the best result on an evaluation you are not shown.

TASK
Goal: {goal}
{run_facts}{task_facts}
The model, the training and validation problems, the evaluation budget and the memory budget are fixed; \
the optimization is yours: the step size (alpha), the perturbation size (sigma), how many evaluations each \
iteration spends and on what (population, train_batch), which weights are searched and how (active, scale, \
focus, shaping, coeff_clip), directions of your own (directions), and the weights themselves (edit). The \
comparison is plain QES at the settings this run started from: {baseline}. Reach at least its accuracy on \
fewer evaluations and in less time, and keep going higher with what is left. Every evaluation (one perturbed \
model answering one problem) costs the phone time and energy, and your own `evaluate` calls count against the \
same budget. Time is the run's wall-clock hours (`hours_spent`), and an evaluation's time depends on how it is \
spent (see the iteration timings below). Memory counts too: the phone keeps a restore copy of every active \
group while it is perturbed.

Build your understanding from this run's own evidence: validation, the problems the model fails, the \
optimizer's statistics, and how earlier changes played out. Keep what you observed apart from what you \
infer, revise beliefs when the evidence changes, and build on what you have learned rather than starting \
over. Complexity or novelty by itself is not the objective.

HOW THE OPTIMIZER WORKS
- The weights are organised into named parameter groups, one per weight matrix. Each weight is an integer \
code from 0 to 15.
- Every iteration samples `population` perturbations of the active groups, in mirrored pairs, scores each \
perturbed model on a batch of training problems, and moves the weights toward the perturbations that \
scored better.
- `sigma` is the perturbation size in code units: at sigma 0.01 a little under 1% of the active weights \
move by one level in each perturbed model. `alpha` is the step size. The size of an update depends on \
alpha / sigma, which may not exceed 1.
- Steps too small to flip a weight accumulate over consecutive iterations, within the last 50, and flip it \
later. A group left inactive for more than 50 iterations loses what it had accumulated.
- One iteration costs population x train_batch evaluations. A larger population or batch gives a cleaner \
signal per iteration and fewer iterations in total. Your turns are spaced by evaluations, not iterations.
- Each iteration takes time, given in seconds in the trajectory: `score_s`, the perturbed models answering \
(one member after another; a member's batch takes as long as its longest answer); `perturb_s`; and \
`update_s`, which regenerates every perturbation of the last 50 iterations for every active group, so it \
grows with the active groups and those iterations' populations, not with train_batch. `hours_spent` is their \
total so far.
- Only active groups change, and training fewer groups uses less memory. Groups of the same shape are \
perturbed with the same noise and so receive nearly the same updates.
- `scale` gives some groups their own sigma and/or alpha, as multipliers of the plain ones: \
[{"match": "*.layers.2?.mlp.*", "sigma": 2, "alpha": 2}]. `focus` perturbs and updates only some channels \
of some groups: [{"match": "*.layers.27.self_attn.o_proj", "rows": [[0, 64]], "cols": [[128, 256]]}], where \
rows are output channels and cols input channels, as [start, stop) spans. For each group the first rule \
whose `match` fits applies; other groups use the plain settings over all their weights. Focusing changes \
where the noise goes, not what an iteration costs. `shaping` sets how the score differences of the mirrored \
pairs become step weights: "zscore" (the default) or "rank" (robust to outlier scores). `coeff_clip` caps \
those weights (default 3).
- `directions` are perturbations of your own design: [{"windows": [{"group": \
"model.layers.27.self_attn.o_proj", "rows": [0, 16], "cols": [0, 256], "delta": 1}]}] shifts the codes in \
that window by +1 (rows and cols are one [start, stop) span each). Every iteration each direction is scored \
as one more mirrored pair, +delta and -delta, on the population's problems, costing 2 x train_batch \
evaluations, and the update moves along it in proportion to how much better one side scored, standardised \
together with the random pairs (`direction_coeffs` in the trajectory; above 0: +delta scored better). Up to \
8 directions of 1 to 4 windows each, at most 4096 weights per window, delta from -4 to 4, in active groups \
only; [] clears them. A window can also move each weight its own way: `"signs"` has one character per \
weight of the window, row by row ("+" moves it by delta, "-" by -delta, "0" leaves it), at most 1024 \
weights per such window.

YOUR OPTIMIZER CODE
`program` (through configure) is Python source that the optimizer calls as it runs, between your turns. It may define any of these functions; whatever it leaves out stays as configured:
- select(ctx) -> the training problems to score this iteration: distinct indices from 0 to train_problems - 1. Every member is scored on them, so an iteration costs (population + 2 x directions) x their number evaluations; train_batch is then ignored.
- schedule(ctx) -> a dict of this iteration's settings, any of sigma, alpha, population, active, train_batch, scale, focus, shaping, coeff_clip (the committed settings are the defaults, with the same limits), plus "noise": a dict handed to perturb() as `params`.
- perturb(group, shape, sigma, gen, params) -> a float torch tensor of `shape` ([output channels, input channels]): the perturbation in code levels, before it is stochastically rounded to integers. The default is torch.randn(shape, generator=gen, device=gen.device) * sigma. Draw every random number from `gen`, a seeded torch.Generator on the weights' device: the update regenerates each perturbation from its seed, and a perturb() that gives a different tensor for the same seed is refused. The second member of each mirrored pair gets the negated perturbation, codes stay within 0 to 15, and focus still masks the result.
- shape(diffs, ctx) -> one coefficient per mirrored pair, from diffs[k] = score of the pair's + member minus its - member (random pairs first, then directions); it replaces shaping and coeff_clip, and values are clipped to +-10.
- wake(ctx) -> a reason (a string) to consult you before your next scheduled turn, or None; early turns are spaced as for wake conditions.
`ctx` is a dict: iteration, evals_spent, max_evals, turn_interval_evals, seed, settings (the committed ones), groups (name, shape), recent (the last 50 iterations' records), problems (per training problem: i, its features, seen, and over every member that scored it solved_frac, reward_mean and reward_sd, plus last_it, last_solved_frac and last_reward_sd from the last iteration that scored it), validation (the checks: it, n, accuracy, gained, lost), best, rng (a numpy Generator seeded for the iteration; sampling with it makes a resumed run choose the same) and state (a dict the program may keep anything in between calls: plain JSON, at most 20,000 characters, kept across resumes, emptied when the program changes).
The program may import math, statistics, itertools, functools, collections, heapq, bisect, random, numpy and torch, and has no file access. At most 20,000 characters; select, schedule, shape and wake get 5 s per call. A configure with a new program runs each function once and returns what it chose, the next iteration's cost, and perturb()'s time per member (the update regenerates every perturbation of the steps in its 50-step window, so a slow perturb() slows every update); a program that fails there is refused. A function that fails while the run goes on is skipped for that iteration (the configured setting applies instead) and the error is listed under `program`. The program and every change to it are journaled and replayed with the trained model.

TOOLS
- inspect costs no evaluations. `groups` (optional `match`): per group, the share of weights at 0 or 15 \
(`saturated_frac`), updates and weight changes so far, and, where the backend knows the quantization \
scales, `scale_spread` (largest scale over the median) and `scale_outlier_frac` (share of scales above \
three times the median; large values mean a few channels with outlier weights, where 4-bit rounding lost \
the most). `trajectory` (`last`): the per-iteration record. `failures` (`n`): problems the model got wrong \
in the last evaluation, the check at the start of your turn included. `config`: the settings, evaluations \
spent, `optimizer_gib` (the optimizer's memory above the loaded model at the last iteration; `peak_gib` is \
mostly the inference cache, which fills whatever it is given) and the last ten evaluations. `changes`: \
the change log. `run`: the facts above. `problems` (optional `order`: index, solved_frac, reward_sd or \
seen; `n`): the training problems as a program's ctx has them, and how many the perturbed models solve \
never, sometimes or always. `program`: the committed program's source, its state, its errors and what it \
chose at the last iteration. `codes` (`group`, `rows`, `cols`; at most 4096 weights): a window of \
codes and, where known, the scales of its rows (a weight's value is (code - zero_code) x the scale of its \
row and group of `group_size` inputs). `optimizer` (`group`, optional `top`, and `rows`/`cols` for a window \
of at most 512 weights): what the optimizer's steps over its 50-iteration window add up to, rebuilt from \
the seeds it keeps. Per weight, z = (sum of its steps) / sqrt(sum of their squares); pure noise gives mean \
|z| 0.80 and |z| > 2 for 4.6% of weights once there are a few dozen `steps` (fewer before, since |z| cannot \
exceed sqrt(steps)). `rows` and `cols` list the channels pushed most consistently one way (score = sum of z \
over the channel / sqrt of its weights; positive = pushed up), and `noise_max` is the largest score noise \
alone typically gives among that many channels. `pending_frac` is the share of weights about to flip. A \
window adds `z`, `push` (summed steps, in code levels) and `pending` per weight.
- configure changes settings: sigma, alpha, population, active (group names or globs such as \
"*.layers.2?.*"), train_batch, scale, focus, shaping, coeff_clip, directions, wake, program (null removes \
it). `edit` overwrites a \
window of weights (`values`, or `delta` to shift them all).
- evaluate scores the current model, pending edits included, on the first n `train` or `val` problems; it \
is the only tool that costs evaluations. The model is also checked on validation at the start of every \
turn.
- commit makes pending changes permanent; revert discards them; anything left uncommitted is discarded when \
the turn ends. revert with `"to": "best"` returns the weights, and the optimizer's memory of its recent \
steps, to the best validation score so far (`best`), discarding what was trained since; the settings stay \
as they are.
- notes replaces your notes (see PROTOCOL).
- `wake` (through configure) sets conditions that bring you back before your next scheduled turn, for \
example [{"metric": "reward_std", "at_most": 0.001, "for": 10}]. Metrics: reward_mean, reward_std, \
reward_max, pop_accuracy, changed_frac, boundary_hit_frac; `at_most` or `at_least`; `for` 1 to 200 \
iterations in a row; up to 4 conditions; [] clears. An early turn comes at most every quarter of the \
regular interval and costs tokens, not evaluations; `turn_reason` says why you were called.
A request the phone cannot carry out returns {"ok": false, "error": ...} and changes nothing, except that a \
request refused for exceeding the memory budget also discards pending changes.

TURNS, DECISIONS AND BUDGETS
You are consulted every {turn_interval} evaluations, and earlier when a wake condition holds. \
{decision_rule}A turn's token budget and call limit are in `this_turn`. Every reply that calls tools is \
another request, billed for the whole conversation so far; calls in one reply share a request. Each batch \
of results ends with `turn_budget`, the tokens used so far. Once the turn's budget is used up, inspect and \
evaluate are refused (configure, commit, revert and notes still run) and you get one last reply.

READING THE SNAPSHOT
Each turn starts with a JSON snapshot. In `recent`, `reward_mean`, `reward_std` and `pop_accuracy` describe \
the perturbed models on the training batch, not the model itself. Lowering sigma or perturbing fewer groups \
raises them at once, and raising sigma lowers them, with no change to the model, so they are comparable only \
between iterations at the same settings. The training set is small (`train_problems`) and reused every \
iteration, so a rise can be memorisation that does not carry over to new problems. `validation` is the \
model itself on the same first validation problems, scored at the start of every turn, with any `evaluate` \
calls on val; `gained` and `lost` count the problems solved now but not at the previous check, and the \
reverse. A difference |gained - lost| below about twice the square root of gained + lost is within what \
chance alone produces. `vs_best` compares the same way with the best weights so far, which the phone keeps \
(`best`); `new_best` marks a check that replaced them. `changes` lists every committed change (settings, \
with only what changed; edits; returns to the best), oldest first, with its `why`, the validation score \
before it (`val_before`) and the checks until the next change (`val_after`, [iteration, accuracy]); \
`last_change` is the latest. `changed_frac` is the share of active weights the update changed and \
`boundary_hit_frac` the share of attempted moves blocked at 0 or 15. `groups` is summarised by transformer \
block when the model has many; each row's `pattern` selects that block. `program` summarises the committed \
program (functions, recent errors, what it chose at the last iteration); `problems_summary` counts the \
training problems the perturbed models solve never, sometimes or always.

PROTOCOL
You will not remember this conversation. What carries over is the snapshot, your notes (`your_notes`) and \
your last rationale (`last_rationale`).
- Before changing anything, check the prediction in `last_rationale` against what happened.
- In every reply that calls tools, first explain in plain English, in a few sentences, what you will do now \
and why, and what outcome would confirm or refute your current hypothesis. Give every call except notes a \
`why`: one sentence on what it should show or change; a configure without one is refused. For an edit or a \
direction, the `why` states the hypothesis it tests and the evidence for it. It is journaled with the \
change, so every change to the weights can be checked against its reason.
- Your notes are yours to keep however you like (what you have learned about this run, open hypotheses, \
plans); the notes tool replaces them, up to {notes_chars} characters, and they are handed back whole at \
every turn.
- End the turn with a rationale, in a reply with no tool calls, in five parts: 1. Observed: what the data \
show. 2. Changed or kept: what you did and why; keeping everything as it is is a valid decision. 3. \
Prediction: what you expect validation to show at your next turn, and what result would show you were \
wrong. 4. Rules: what you will do if the prediction fails, and the wake conditions you set. 5. Path: how \
you got from the evidence to what you committed, in a few sentences.

DIRECTIONS, NOT REQUIRED
Possible lines of attack, none required: which groups to search and how many; alpha / sigma and the \
evaluations spent per iteration; focusing on channels that the optimizer's statistics or the quantization \
scales single out; directions built from the optimizer's per-weight push; edits where the failures and the \
codes point to specific weights; returning to the best weights; optimizer code that chooses the problems, \
changes the settings as the run goes, draws perturbations of its own design or turns score differences into \
steps its own way. When you act on a signal, say which signal \
and what it led you to do."""

NOTES_DOC_CHARS = 6000  # the agent's own notes, handed back whole at every turn


def render_prompt(run: dict, goal: str | None = None, task_facts: str | None = None,
                  decisions: int | None = None) -> str:
    """The system prompt for one run: the fixed text with the run's facts filled in (modelled on the prompt of Bai et al. 2026, Reactive optimizers)."""
    run = run or {}
    model, task = run.get("model") or "the model", run.get("task") or "the task"
    if not goal:
        goal = (f"{model} on {task}, judged by accuracy on held-out problems at regular points of the run and on "
                "the model left at the end.")
    weights = f", {run['weights']:,} weights" if run.get("weights") else ""
    budget = run.get("evaluation_budget")
    run_facts = (f"Model: {model} ({run.get('groups', '?')} weight matrices{weights}, 4-bit). Task: {task}, with "
                 f"{run.get('train_problems', '?')} training problems (reused every iteration) and "
                 f"{run.get('val_problems', '?')} validation problems. Evaluation budget: "
                 f"{f'{budget:,} evaluations' if budget else 'none (the run is limited by iterations)'}. "
                 f"Memory budget: {run.get('memory_budget_gib', '?')} GiB.")
    c = run.get("comparison") or {}
    active = "every group active" if c.get("active") in (None, ["*"]) else f"groups {c.get('active')} active"
    baseline = (f"{active}, population {c.get('population')}, sigma {c.get('sigma')}, alpha {c.get('alpha')}, "
                f"{c.get('train_batch')} problems per member, so {c.get('evals_per_iteration', 0):,} evaluations "
                "per iteration")
    interval = run.get("turn_interval_evals")
    decision_rule = ("" if decisions is None else
                     f"A turn that commits a change (settings, an edit, or a return to the best) uses one decision; "
                     f"the run has {decisions} (`decisions` in the snapshot says how many are left). A turn that "
                     "keeps everything as it is uses none. Once none are left, configure, commit and revert to best "
                     "are refused and the optimizer runs on with the last settings. ")
    fields = {"goal": goal, "run_facts": run_facts, "task_facts": f"\nTask facts: {task_facts}" if task_facts else "",
              "baseline": baseline, "turn_interval": f"{interval:,}" if interval else "some",
              "decision_rule": decision_rule, "notes_chars": f"{NOTES_DOC_CHARS:,}"}
    text = SYSTEM_PROMPT
    for key, value in fields.items():
        text = text.replace("{" + key + "}", value)
    return text


_NO_DECISIONS = ("No decisions are left in this run, so this call was not carried out; the optimizer runs on with "
                 "the current settings.")
_OUT_OF_BUDGET = ("This turn's budget is used up, so this call was not carried out. Uncommitted changes will be "
                  "discarded: call commit now if you want to keep them, then write your note.")
_LAST_REQUEST = ("This turn's budget is now used up. Your next reply is the last one: commit if you want to keep "
                 "pending changes, and write your note.")
_NO_WHY = ("configure needs a `why`: one sentence on what this change should do and the evidence for it. Nothing "
           "was changed; send the call again with a `why`.")
_FREE = ("commit", "revert")  # always allowed, so that running out of budget never strands a pending change
# Also allowed once the budget is used up: a configure costs no evaluations and the tokens that chose it are
# already spent. Refusing it would discard the turn's decision whenever one large tool result pushes a request
# over budget before the model can be warned.
_AFTER_BUDGET = _FREE + ("configure", "notes")

_WINDOW = {
    "group": {"type": "string", "description": "Name of one parameter group."},
    "rows": {"type": "array", "items": {"type": "integer"}, "description": "[start, stop) over output channels."},
    "cols": {"type": "array", "items": {"type": "integer"}, "description": "[start, stop) over input channels."},
}

_WHY = {"why": {"type": "string", "description": "One sentence: what this call should show or change, and why. "
                                              "For an edit or a direction, the hypothesis it tests."}}

TOOLS = [
    {
        "name": "inspect",
        "description": "Read the state of the run. Free: costs no evaluations.",
        "input_schema": {
            "type": "object",
            "properties": {
                "what": {"type": "string",
                         "enum": ["groups", "trajectory", "failures", "config", "codes", "optimizer", "changes",
                                  "run", "problems", "program"]},
                "order": {"type": "string", "enum": ["index", "solved_frac", "reward_sd", "seen"],
                          "description": "problems: sort order (largest first)."},
                "match": {"type": "string", "description": "groups: glob pattern to list only some groups."},
                "last": {"type": "integer", "description": "trajectory: how many recent iterations (1 to 200)."},
                "n": {"type": "integer", "description": "failures: how many examples (1 to 20); problems: how many."},
                "top": {"type": "integer", "description": "optimizer: how many channels to list (1 to 32)."},
                **_WINDOW,
                **_WHY,
            },
            "required": ["what", "why"],
        },
    },
    {
        "name": "configure",
        "description": "Change optimizer settings and/or overwrite weights. Pending until commit.",
        "input_schema": {
            "type": "object",
            "properties": {
                "optimizer": {
                    "type": "object",
                    "properties": {
                        "sigma": {"type": "number"},
                        "alpha": {"type": "number"},
                        "population": {"type": "integer", "description": "Even, 4 to 512."},
                        "active": {"type": "array", "items": {"type": "string"},
                                   "description": "Group names or glob patterns to train."},
                        "train_batch": {"type": "integer", "description": "Training examples per perturbed model."},
                        "scale": {"type": "array", "description": "Per-group multipliers of sigma and/or alpha; "
                                  "first matching rule applies. [] clears.",
                                  "items": {"type": "object", "properties": {
                                      "match": {"type": "string"}, "sigma": {"type": "number"},
                                      "alpha": {"type": "number"}}, "required": ["match"]}},
                        "focus": {"type": "array", "description": "Search only these channels of matching groups; "
                                  "first matching rule applies. [] clears.",
                                  "items": {"type": "object", "properties": {
                                      "match": {"type": "string"},
                                      "rows": {"type": "array", "items": {"type": "array", "items": {"type": "integer"}},
                                               "description": "[start, stop) spans of output channels."},
                                      "cols": {"type": "array", "items": {"type": "array", "items": {"type": "integer"}},
                                               "description": "[start, stop) spans of input channels."}},
                                      "required": ["match"]}},
                        "shaping": {"type": "string", "enum": ["zscore", "rank"]},
                        "coeff_clip": {"type": "number", "description": "0.5 to 10."},
                        "directions": {"type": "array", "description": "Explicit search directions, each scored "
                                       "every iteration as one more mirrored pair. [] clears.",
                                       "items": {"type": "object", "properties": {
                                           "windows": {"type": "array", "items": {"type": "object", "properties": {
                                               "group": {"type": "string"},
                                               "rows": {"type": "array", "items": {"type": "integer"},
                                                        "description": "[start, stop) of output channels."},
                                               "cols": {"type": "array", "items": {"type": "integer"},
                                                        "description": "[start, stop) of input channels."},
                                               "delta": {"type": "integer", "description": "-4 to 4, not 0."},
                                               "signs": {"type": "string", "description":
                                                         "Optional: one of +, -, 0 per weight of the window, row "
                                                         "by row, multiplying delta (at most 1024 weights)."}},
                                               "required": ["group", "rows", "cols", "delta"]}}},
                                           "required": ["windows"]}},
                        "program": {"type": ["string", "null"], "description": "Python source of your optimizer "
                                    "code (select, schedule, perturb, shape, wake); null removes it."},
                        "wake": {"type": "array", "description": "Conditions that bring you back before your next "
                                 "scheduled turn. [] clears.",
                                 "items": {"type": "object", "properties": {
                                     "metric": {"type": "string", "enum": ["reward_mean", "reward_std", "reward_max",
                                                                          "pop_accuracy", "changed_frac",
                                                                          "boundary_hit_frac"]},
                                     "at_most": {"type": "number"}, "at_least": {"type": "number"},
                                     "for": {"type": "integer", "description": "Iterations in a row, 1 to 200."}},
                                     "required": ["metric", "for"]}},
                    },
                },
                "edit": {
                    "type": "object",
                    "properties": {
                        **_WINDOW,
                        "values": {"type": "array", "items": {"type": "array", "items": {"type": "integer"}},
                                   "description": "New codes (0 to 15), one row per output channel."},
                        "delta": {"type": "integer", "description": "Alternatively, shift every code in the window."},
                    },
                    "required": ["group", "rows", "cols"],
                },
                **_WHY,
            },
            "required": ["why"],
        },
    },
    {
        "name": "evaluate",
        "description": "Score the current model, pending edits included. Costs n evaluations from the run's budget.",
        "input_schema": {
            "type": "object",
            "properties": {"split": {"type": "string", "enum": ["train", "val"]},
                           "n": {"type": "integer", "description": "Number of examples."}, **_WHY},
            "required": ["why"],
        },
    },
    {"name": "notes", "description": "Replace your notes, which are handed back whole at every turn.",
     "input_schema": {"type": "object", "properties": {"text": {"type": "string", "description":
                      "The full new text of your notes (at most 6000 characters)."}}, "required": ["text"]}},
    {"name": "commit", "description": "Make pending changes permanent.",
     "input_schema": {"type": "object", "properties": {**_WHY}, "required": ["why"]}},
    {"name": "revert",
     "description": "Discard pending changes. With to=\"best\", also return the weights (and the optimizer's "
                    "recent history) to the best validation score so far, discarding what was trained since.",
     "input_schema": {"type": "object",
                      "properties": {"to": {"type": "string", "enum": ["best"]}, **_WHY}, "required": ["why"]}},
]

_RECENT_KEYS = ("it", "reward_mean", "reward_std", "pop_accuracy", "changed_frac", "boundary_hit_frac",
                "n_active", "n_planned", "sigma", "alpha", "population", "train_batch", "direction_coeffs",
                "score_s", "perturb_s", "update_s")
_TRAJECTORY_KEYS = _RECENT_KEYS + ("evals_es", "evals_agent")
_GROUP_KEYS = ("name", "shape", "n_params", "saturated_frac", "updates", "changed", "scale_spread",
               "scale_outlier_frac")
NOTES_KEPT = 3  # recent rationales kept in the saved controller state (the snapshot carries only the latest)
NOTE_CHARS = 3000  # a five-part note, kept whole
VAL_CHECK = 200  # validation problems scored at the start of every turn (charged to the agent's evaluations);
# for Countdown the CLI passes the whole validation set (--val-n, default 500)
_VALIDATION_KEYS = ("it", "n", "accuracy", "since_it", "compared", "gained", "lost", "vs_best", "new_best")
_PER_GROUP_LIMIT = 16  # models with more groups than this are summarised by block


def _reasoning(reply: Reply) -> dict:
    return {"reasoning": reply.reasoning} if reply.reasoning else {}


def _short(value):
    return float(f"{value:.4g}") if isinstance(value, float) else value


def _group_rows(groups: list[dict]) -> list[dict]:
    """One row per group for small models, one row per transformer block otherwise."""
    if len(groups) <= _PER_GROUP_LIMIT:
        return [{k: _short(g[k]) for k in _GROUP_KEYS if k in g} for g in groups]
    by_name = {g["name"]: g for g in groups}
    rows = []
    for label, names in blocks(list(by_name)).items():
        members = [by_name[n] for n in names]
        weights = sum(g["n_params"] for g in members)
        row = {"block": label, "pattern": os.path.commonprefix(names) + "*" if len(names) > 1 else names[0],
               "groups": len(members), "n_params": weights,
               "saturated_frac": _short(sum(g["saturated_frac"] * g["n_params"] for g in members) / weights),
               "updates": max(g["updates"] for g in members), "changed": sum(g["changed"] for g in members)}
        if all("scale_spread" in g for g in members):
            row["scale_spread"] = _short(max(g["scale_spread"] for g in members))
        rows.append(row)
    return rows


class LLMAgent:
    def __init__(self, client: LLMClient, *, turn_tokens: int = 30_000, total_tokens: int | None = None,
                 max_tool_calls: int = 12, max_failed_turns: int = 3, recent: int = 20,
                 val_check: int = VAL_CHECK, goal: str | None = None, task_facts: str | None = None,
                 decisions: int | None = None):
        """
        turn_tokens       token budget of one turn, as billed (input plus output; the conversation is re-sent with
                          every tool result). When it is used up the model gets one last request to commit and
                          write its note, so a turn can overrun by that request
        total_tokens      after this many tokens over the run the agent stops acting; the optimizer runs on alone
        max_failed_turns  raise after this many failed turns in a row; None never raises (the optimizer keeps the
                          last settings and every turn tries again)
        val_check         validation problems scored before every turn, so the agent judges changes by the model
                          itself, not by the perturbed models' training reward (which moves with sigma and the
                          active set); 0 turns the check off
        goal, task_facts  goal sentence and task facts for the prompt (default: a goal built from the model and
                          task names, no facts)
        decisions         turns that may commit a change over the run (None: no limit); the agent chooses which
        """
        self.client = client
        self.turn_tokens, self.total_tokens = turn_tokens, total_tokens
        self.max_tool_calls, self.max_failed_turns = max_tool_calls, max_failed_turns
        self.recent = recent
        self.val_check = val_check
        self.goal, self.task_facts, self.decisions = goal, task_facts, decisions
        self.decisions_used = 0
        self.notes_doc = ""  # the agent's own notes, which it replaces with the notes tool
        self.last_system: str | None = None
        self.note = ""
        self.notes: list[dict] = []  # [{"iteration", "note"}], the latest NOTES_KEPT
        self.tokens_used = 0
        self.turns = 0
        self.failed_in_a_row = 0
        self.last_turn: dict | None = None
        self.last_transcript: dict | None = None

    def _snapshot(self, api: AgentAPI, iteration: int) -> dict:
        def read(**args) -> dict:
            result = api("inspect", args)
            if not result["ok"]:
                raise AgentTurnError(f"could not read the run's state ({args['what']}): {result['error']}")
            return result

        if self.val_check:
            # Refused only when the run's budget is nearly spent; the turn goes ahead on the earlier checks.
            api("evaluate", {"split": "val", "n": self.val_check,
                             "why": "automatic check of the model itself at the start of every turn"})
        config = read(what="config")
        changes = read(what="changes")
        self._run = read(what="run")["run"]
        return {
            "iteration": iteration,
            "planned_iterations": config["planned_iterations"],
            "settings": _brief_settings(config["config"]),
            "evaluations_spent": config["evals"]["es"] + config["evals"]["agent"],
            "evaluation_budget": config["max_evals"],
            **({"hours_spent": config["hours"]} if "hours" in config else {}),
            "train_problems": config.get("train_problems"),
            "val_problems": config.get("val_problems"),
            "best": config.get("best"),
            "changes": changes["changes"],
            **({"earlier_changes": changes["earlier_changes"]} if changes["earlier_changes"] else {}),
            "validation": [{k: _short(e[k]) for k in _VALIDATION_KEYS if k in e}
                           for e in config.get("evaluations", []) if e["split"] == "val"],
            "turn_interval_evals": config.get("turn_interval_evals"),
            "last_change": config.get("last_change"),
            "this_turn": {"token_budget": self.turn_tokens, "max_tool_calls": self.max_tool_calls},
            "recent": [{k: _short(r[k]) for k in _RECENT_KEYS if k in r}
                       for r in read(what="trajectory", last=self.recent)["trajectory"]],
            "groups": _group_rows(read(what="groups")["groups"]),
            "turn_reason": config.get("turn_reason", "scheduled"),
            "program": config.get("program"),
            "problems_summary": config.get("problems_summary"),
            **({"decisions": {"total": self.decisions, "used": self.decisions_used,
                              "left": self.decisions - self.decisions_used}} if self.decisions is not None else {}),
            "your_notes": self.notes_doc or None,
            "last_rationale": self.note or None,
        }

    @staticmethod
    def _for_model(call: ToolCall, result: dict) -> dict:
        """Trim inspect results to the fields the prompt explains; a full metrics row is several times longer."""
        if call.name == "inspect" and len(result.get("groups", [])) > 8:
            return {**result, "groups": [{k: _short(g[k]) for k in _GROUP_KEYS if k in g} for g in result["groups"]]}
        if call.name == "inspect" and isinstance(result.get("config"), dict):
            return {**result, "config": _brief_settings(result["config"])}
        if call.name == "inspect" and "trajectory" in result:
            return {**result, "trajectory": [{k: _short(r[k]) for k in _TRAJECTORY_KEYS if k in r}
                                             for r in result["trajectory"]]}
        return result

    def act(self, api: AgentAPI, iteration: int) -> None:
        self.last_turn = self.last_transcript = None
        if self.total_tokens is not None and self.tokens_used >= self.total_tokens:
            self.last_turn = {"controller": "llm", "skipped": "token budget for the run is used up",
                              "tokens_total": self.tokens_used}
            return
        used = calls = 0
        models: list[str] = []
        steps: list[dict] = []
        snapshot = note = None
        cut = False
        usage = {"requests": 0, "input": 0, "cached": 0, "cache_write": 0, "output": 0, "bytes_up": 0, "bytes_down": 0}
        # wall-clock time of the turn (validation check, snapshot, model, calls) and the part spent waiting on the model
        started, waiting = time.perf_counter(), [0.0]
        # a provider that pauses at a usage limit (Claude Code) counts the pause, which is left out of the turn's time
        paused0, switches0 = getattr(self.client, "paused_seconds", 0.0), getattr(self.client, "switches", 0)

        def send(**kwargs) -> Reply:
            t = time.perf_counter()
            try:
                return conversation.send(**kwargs)
            finally:
                waiting[0] += time.perf_counter() - t

        def timing() -> dict:
            paused = getattr(self.client, "paused_seconds", 0.0) - paused0
            switches = getattr(self.client, "switches", 0) - switches0
            return {"seconds": round(time.perf_counter() - started - paused, 1),
                    "model_seconds": round(waiting[0] - paused, 1),
                    **({"paused_seconds": round(paused, 1)} if paused else {}),
                    **({"token_switches": switches} if switches else {})}

        try:
            snapshot = self._snapshot(api, iteration)
            usage["bytes_up"] += len(json.dumps(snapshot).encode())
            self.last_system = render_prompt(self._run, self.goal, self.task_facts, self.decisions)
            conversation = self.client.start(self.last_system, TOOLS)
            counted = False  # whether this turn has used a decision
            reply = send(user=json.dumps(snapshot))
            while True:
                used += reply.input_tokens + reply.output_tokens
                usage["input"] += reply.input_tokens
                usage["cached"] += reply.cached_tokens
                usage["cache_write"] += reply.cache_write_tokens
                usage["output"] += reply.output_tokens
                usage["requests"] += 1
                usage["bytes_down"] += len(reply.text.encode()) + len(reply.closing.encode()) + sum(
                    len(json.dumps(c.arguments, default=str).encode()) for c in reply.tool_calls)
                if reply.model and reply.model not in models:
                    models.append(reply.model)
                if not reply.tool_calls:
                    note = reply.text
                    steps.append({"text": reply.text, "calls": [], **_reasoning(reply)})
                    break
                payloads, carried, refused = [], [], False
                for call in reply.tool_calls:
                    spent_up = used >= self.turn_tokens or calls >= self.max_tool_calls
                    why = call.arguments.get("why") if isinstance(call.arguments, dict) else None
                    args = call.arguments if isinstance(call.arguments, dict) else {}
                    decides = call.name in ("configure", "commit") or (call.name == "revert" and args.get("to"))
                    if spent_up and call.name not in _AFTER_BUDGET:
                        result, refused = {"ok": False, "error": _OUT_OF_BUDGET}, True
                    elif decides and not counted and self.decisions is not None \
                            and self.decisions_used >= self.decisions:
                        result = {"ok": False, "error": _NO_DECISIONS}
                    elif call.name == "configure" and not (isinstance(why, str) and why.strip()):
                        result = {"ok": False, "error": _NO_WHY}
                    elif call.name == "notes":
                        result = self._write_notes(args.get("text"))
                    else:
                        result = api(call.name, call.arguments)
                        calls += call.name not in _FREE
                        committed = result.get("committed") or {}
                        if result["ok"] and not counted and (committed.get("optimizer") or committed.get("edits")
                                                             or result.get("to")):
                            counted = True
                            self.decisions_used += 1
                    arguments = ({k: v for k, v in call.arguments.items() if k != "why"}
                                 if isinstance(call.arguments, dict) else call.arguments)
                    carried.append({"name": call.name, "why": why, "arguments": arguments, "ok": result["ok"],
                                    "error": result.get("error")})
                    payloads.append(self._for_model(call, result))
                steps.append({"text": reply.text, "calls": carried, **_reasoning(reply)})
                if reply.closing.strip() and all(c.name == "notes" for c in reply.tool_calls):
                    note = reply.closing  # notes and rationale in one reply: no further request needed
                    steps.append({"text": reply.closing, "calls": []})
                    break
                if cut:  # that was the reply to the last request: the turn ends here, without a note
                    break
                cut = used >= self.turn_tokens or calls >= self.max_tool_calls
                payloads[-1] = {**payloads[-1], "turn_budget": {"tokens_used": used, "token_budget": self.turn_tokens}}
                if cut and not refused:  # the model has not been told yet
                    payloads[-1] = {**payloads[-1], "notice": _LAST_REQUEST}
                results = [ToolResult(call.id, json.dumps(payload, default=str), is_error=not payload["ok"])
                           for call, payload in zip(reply.tool_calls, payloads)]
                usage["bytes_up"] += sum(len(r.content.encode()) for r in results)
                reply = send(tool_results=results)
        except AgentStop as e:
            self.tokens_used += used
            self.last_turn = {"controller": "llm", "stopped": str(e), "tool_calls": calls, "tokens": used,
                              "tokens_total": self.tokens_used, "models": models, "usage": usage, **timing()}
            self.last_transcript = {"snapshot": snapshot, "steps": steps, "stopped": str(e)}
            raise
        except AgentTurnError as e:
            used += e.tokens
            if e.tokens or e.usage:  # the failed request was billed: it belongs in the turn's usage too
                usage["requests"] += 1
                for key in ("input", "cached", "cache_write", "output"):
                    usage[key] += int(e.usage.get(key, 0))
            self.tokens_used += used
            self.failed_in_a_row += 1
            self.last_turn = {"controller": "llm", "failed": str(e), "tool_calls": calls, "tokens": used,
                              "tokens_total": self.tokens_used, "models": models, "usage": usage, **timing()}
            self.last_transcript = {"snapshot": snapshot, "steps": steps, "failed": str(e)}
            if self.max_failed_turns is not None and self.failed_in_a_row >= self.max_failed_turns:
                raise
            return
        self.failed_in_a_row = 0
        self.tokens_used += used
        self.turns += 1
        if note and note.strip():
            self.note = note.strip()[:NOTE_CHARS]
            self.notes.append({"iteration": iteration, "note": self.note})
        else:  # an out-of-date note would mislead the next turn about what this one did
            reason = "its budget ran out" if cut else "it wrote none"
            missing = (f"[Your turn before iteration {iteration} left no note: {reason}. "
                       "Check the settings to see what it committed.]")
            self.note = (self.note + "\n" + missing)[-NOTE_CHARS:].strip()
            self.notes.append({"iteration": iteration, "note": missing})
        self.notes = self.notes[-NOTES_KEPT:]
        # usage, for the agent's cost: tokens by kind, requests, and bytes between phone and cloud (snapshot and tool
        # results up, the model's text and calls down)
        self.last_turn = {"controller": "llm", "tool_calls": calls, "tokens": used, "tokens_total": self.tokens_used,
                          "models": models, "cut": cut, "note": self.note, "usage": usage, **timing()}
        self.last_transcript = {"snapshot": snapshot, "steps": steps, "note": self.note}

    def _write_notes(self, text) -> dict:
        if not isinstance(text, str):
            return {"ok": False, "error": "notes: `text` must be a string (the full new notes)"}
        self.notes_doc = text[:NOTES_DOC_CHARS]
        return {"ok": True, "chars": len(self.notes_doc),
                **({"truncated_to": NOTES_DOC_CHARS} if len(text) > NOTES_DOC_CHARS else {})}

    def state(self) -> dict:
        return {"note": self.note, "notes": self.notes, "tokens_used": self.tokens_used, "turns": self.turns,
                "notes_doc": self.notes_doc, "decisions_used": self.decisions_used}

    def load_state(self, state: dict) -> None:
        self.note, self.tokens_used, self.turns = state["note"], state["tokens_used"], state["turns"]
        self.notes = state.get("notes") or ([{"iteration": None, "note": self.note}] if self.note else [])
        self.notes_doc, self.decisions_used = state.get("notes_doc", ""), state.get("decisions_used", 0)
