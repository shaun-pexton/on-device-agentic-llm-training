"""Training loop: the local optimizer runs every iteration, and the agent is consulted at intervals.

Agent turns and periodic reports are scheduled by evaluations, not iterations. The unit is the cost of one
iteration at the run's first settings, so `agent_every=10` means every ten iterations' worth of evaluations. An
agent that makes iterations cheaper therefore gets no more turns or test reports than the plain baseline, which
keeps the arms comparable.
"""
from __future__ import annotations

import json
import os
from typing import Callable, Protocol

from .runtime import Runtime

AgentAPI = Callable[[str, dict], dict]  # (operation, arguments) -> result; this is Runtime.call


class Controller(Protocol):
    """Controllers issue training operations through `api`. A Python controller runs in the runtime's process
    and has that process's access. The cloud model receives the system prompt, a snapshot of the run and the
    results of its requests.
    """

    def act(self, api: AgentAPI, iteration: int) -> None: ...

    # Optional, used when present:
    #   last_turn: dict | None        what to record about the turn just taken (tokens, choice made, ...)
    #   last_transcript: dict | None  the full exchange of that turn, appended to agent_turns.jsonl
    #   state() -> dict               JSON state saved after every turn
    #   load_state(state) -> None     restore it when a run is resumed


class NoAgent:
    """Run plain QES without controller intervention."""

    def act(self, api: AgentAPI, iteration: int) -> None:
        pass


class Scripted:
    """Replays a fixed script {iteration: [(operation, arguments), ...]}. For tests and ablations.

    An entry runs at the first agent turn at or after its iteration. With strict=True (the default) a failed
    operation raises, and train() raises if an entry never ran, so a typo cannot quietly turn an ablation into
    the plain baseline.
    """

    def __init__(self, script: dict[int, list[tuple[str, dict]]], strict: bool = True):
        self.script, self.strict = dict(script), strict
        self.done: set[int] = set()
        self.log: list[tuple[int, str, dict]] = []

    def check_schedule(self, iterations: int) -> None:
        never = sorted(k for k in self.script if not 0 <= k < iterations)
        if never:
            raise ValueError(f"script entries for iterations {never} are outside the run's {iterations} iterations")

    def act(self, api: AgentAPI, iteration: int) -> None:
        for key in sorted(k for k in self.script if k <= iteration and k not in self.done):
            self.done.add(key)
            for op, args in self.script[key]:
                result = api(op, args)
                self.log.append((iteration, op, result))
                if self.strict and not result["ok"]:
                    raise RuntimeError(f"scripted {op} at iteration {iteration} failed: {result['error']}")

    def unfired(self) -> list[int]:
        return sorted(set(self.script) - self.done)

    def state(self) -> dict:
        return {"done": sorted(self.done)}

    def load_state(self, state: dict) -> None:
        self.done = set(state["done"])


def _write_json(path, payload) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload))
    os.replace(tmp, path)


def train(rt: Runtime, iterations: int, controller: Controller | None = None, *, agent_every: int = 10,
          max_evals: int | None = None, report_every: int = 0, report_split: str = "val",
          report_n: int | None = None, final_report: bool = False, log: Callable[[str], None] = print) -> None:
    """Train until the run has done `iterations` ES steps in total or its evaluation budget is used up.

    iterations    counts from the start of the run, so a resumed run stops where the original would have
    agent_every   units between agent turns (see the module docstring for the unit)
    max_evals     sets the run's evaluation budget; give every arm of a comparison the same value. The
                  run stops before a step that would exceed it, so no arm overshoots
    report_every  units between periodic measurements on `report_split`, which are not charged
    final_report  measure once more at the end, before the journal is closed
    """
    if agent_every < 1 or report_every < 0:
        raise ValueError("agent_every must be >= 1 and report_every >= 0")
    if max_evals is not None:
        rt.set_max_evals(max_evals)
    if isinstance(controller, Scripted):
        controller.check_schedule(iterations)
    if controller is not None and report_split == "val" and (report_every or final_report):
        log("note: 'val' is the split the agent can evaluate on, so it flatters an agent run; report on 'test'")
    rt.planned_iterations = iterations

    turn_gap, report_gap = agent_every * rt.unit_evals, report_every * rt.unit_evals
    rt.turn_interval = turn_gap if controller is not None else None
    next_turn, next_report = 0, report_gap
    # Early turns: when one of the agent's wake conditions holds (counted from its last turn), at most one per
    # quarter of the regular interval. They do not move the regular schedule. Like any LLM turn, an early turn
    # starts with the agent's validation check, which is charged to its evaluations.
    wake_gap = max(1, turn_gap // 4)
    last_turn_at, wake_floor = None, rt.it
    # When the next turn and report are due, and the controller's own state, survive a restart.
    schedule = rt.run_dir / "controller.json" if rt.run_dir else None
    if rt.it > 0 or rt.spent() > 0:
        saved = {}
        if schedule and schedule.exists():
            try:
                saved = json.loads(schedule.read_text())
            except ValueError:
                log(f"warning: {schedule} is unreadable; the agent's saved state is lost")
        # Without a record: a turn that falls exactly on the current point is still due (turns come before
        # a step), while a report there has been made (reports come after one).
        next_turn = saved.get("next_turn", -(-rt.spent() // turn_gap) * turn_gap)
        next_report = saved.get("next_report", (rt.spent() // report_gap + 1) * report_gap if report_gap else 0)
        last_turn_at, wake_floor = saved.get("last_turn_at", rt.spent()), saved.get("wake_floor", rt.it)
        if controller is not None and saved.get("state") is not None and hasattr(controller, "load_state"):
            controller.load_state(saved["state"])

    def save_schedule() -> None:
        if schedule:
            state = controller.state() if controller is not None and hasattr(controller, "state") else None
            _write_json(schedule, {"next_turn": next_turn, "next_report": next_report, "last_turn_at": last_turn_at,
                                   "wake_floor": wake_floor, "state": state})

    def budget_left() -> bool:
        return rt.max_evals is None or rt.spent() + rt.step_evals() <= rt.max_evals

    while rt.it < iterations and budget_left():
        woken = None
        if (controller is not None and rt.spent() < next_turn and (rt.cfg.wake or rt.wake_hooked)
                and (last_turn_at is None or rt.spent() - last_turn_at >= wake_gap)):
            woken = rt.wake_check(wake_floor)
        if controller is not None and (rt.spent() >= next_turn or woken):
            rt.turn_reason = f"woken early: {woken}" if woken else "scheduled"
            if woken:
                log(f"it {rt.it:4d}  agent woken early: {woken}")
            try:
                controller.act(rt.call, rt.it)
            finally:  # also when the turn raised: nothing half-done is kept, and the turn is on record
                if rt.end_agent_turn():
                    log(f"it {rt.it:4d}  agent left uncommitted changes; reverted")
                turn = getattr(controller, "last_turn", None)
                if turn:
                    rt.log_event("agent_turn", turn)
                    log(f"it {rt.it:4d}  agent: {json.dumps(turn, default=str)[:160]}")
                transcript = getattr(controller, "last_transcript", None)
                if transcript and rt.run_dir:
                    with (rt.run_dir / "agent_turns.jsonl").open("a") as f:
                        f.write(json.dumps({"it": rt.it, **transcript}, default=str) + "\n")
            while next_turn <= rt.spent():
                next_turn += turn_gap
            last_turn_at, wake_floor = rt.spent(), rt.it
            save_schedule()
            if not budget_left():  # the turn's own evaluations may have used what was left
                break
        rec = rt.es_step()
        log(f"it {rec['it']:4d}  pop reward {rec['reward_mean']:.4f}  pop acc {rec['pop_accuracy']:.3f}  "
            f"changed {rec['changed_frac']:.2e}  active {rec['n_active']}  "
            f"evals {rt.spent()}  peak {rec['peak_gib']:.2f} GiB")
        if report_gap and rt.spent() >= next_report:
            r = rt.report(report_split, report_n)
            log(f"it {rec['it']:4d}  {report_split} accuracy {r['accuracy']:.3f}  reward {r['reward']:.4f}")
            while next_report <= rt.spent():
                next_report += report_gap
            save_schedule()

    if rt.it < iterations:
        log(f"stopping before iteration {rt.it}: {rt.spent()} of {rt.max_evals} evaluations used, "
            f"the next step needs {rt.step_evals()}")
    if final_report:
        r = rt.report(report_split, report_n)  # before the journal is closed, so `end` means truly finished
        log(f"final  {report_split} accuracy {r['accuracy']:.3f}  reward {r['reward']:.4f}")
    rt.finish()
    if isinstance(controller, Scripted) and controller.strict and controller.unfired():
        raise RuntimeError(f"script entries for iterations {controller.unfired()} never ran (the run ended first)")
