"""Controllers that steer the optimizer without an LLM.

The cosine schedule and the block bandit provide baselines for comparing controllers at the same evaluation
budget. Both use the same five-operation interface as the LLM agent.
"""
from __future__ import annotations

import math
import re

from .loop import AgentAPI


def _must(result: dict) -> dict:
    if not result["ok"]:
        raise RuntimeError(f"controller request failed: {result['error']}")
    return result


def blocks(names: list[str]) -> dict[str, list[str]]:
    """Group parameter-group names by the first number in them, which is the block index in a transformer."""
    out: dict[str, list[str]] = {}
    for name in names:
        found = re.search(r"\d+", name)
        out.setdefault(f"block {found.group()}" if found else "other", []).append(name)
    return out


def arms_from(names: list[str], n_arms: int) -> dict[str, list[str]]:
    """Split the model into at most `n_arms` contiguous runs of blocks."""
    by_block = blocks(names)
    labels = list(by_block)
    if len(labels) <= n_arms:
        return by_block
    size = math.ceil(len(labels) / n_arms)
    out = {}
    for start in range(0, len(labels), size):
        chunk = labels[start:start + size]
        label = chunk[0] if len(chunk) == 1 else f"{chunk[0]} to {chunk[-1].removeprefix('block ')}"
        out[label] = [name for block in chunk for name in by_block[block]]
    return out


class CosineSigma:
    """Decay sigma along a cosine from its starting value to `final_fraction` of it over the run.

    alpha is scaled with sigma, so the step-to-noise ratio stays what it was. Progress through the
    run is measured in evaluations when the run has an evaluation budget, otherwise in iterations.
    """

    def __init__(self, final_fraction: float = 0.1):
        self.final = final_fraction
        self.base: list[float] | None = None
        self.last_turn: dict | None = None

    def act(self, api: AgentAPI, iteration: int) -> None:
        state = _must(api("inspect", {"what": "config"}))
        if self.base is None:
            self.base = [state["config"]["sigma"], state["config"]["alpha"]]
        if state["max_evals"]:
            progress = (state["evals"]["es"] + state["evals"]["agent"]) / state["max_evals"]
        else:
            progress = iteration / max(1, state["planned_iterations"] or 1)
        factor = self.final + (1 - self.final) * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
        _must(api("configure", {"optimizer": {"sigma": self.base[0] * factor, "alpha": self.base[1] * factor}}))
        _must(api("commit", {}))
        self.last_turn = {"controller": "cosine", "progress": progress, "sigma": self.base[0] * factor}

    def state(self) -> dict:
        return {"base": self.base}

    def load_state(self, state: dict) -> None:
        self.base = state["base"]


class BlockBandit:
    """Choose which transformer blocks to train using an upper confidence bound (UCB).

    Split the blocks into at most `n_arms` adjacent groups and try each group once. At each turn, credit the
    group trained since the last choice with the change in mean population reward from the first half of those
    iterations to the second. Then favour groups with larger average gains, with an exploration bonus for groups
    tried less often.

    For example, with four groups and 30 turns (300 iterations, a turn every 10), 26 turns remain after the
    initial trials. A group can accumulate updates over consecutive turns.
    """

    def __init__(self, n_arms: int = 4, exploration: float = 1.0, arms: dict[str, list[str]] | None = None):
        self.n_arms, self.c = n_arms, exploration
        self.arms = arms
        self.pulls: dict[str, int] = {}
        self.credit: dict[str, float] = {}  # summed credit per arm
        self.gains: list[float] = []
        self.current: str | None = None
        self.started_at = 0
        self.last_turn: dict | None = None

    def act(self, api: AgentAPI, iteration: int) -> None:
        if self.arms is None:
            groups = _must(api("inspect", {"what": "groups"}))["groups"]
            self.arms = arms_from([g["name"] for g in groups], self.n_arms)

        gain = None
        if self.current is not None:
            recent = _must(api("inspect", {"what": "trajectory", "last": 200}))["trajectory"]
            rewards = [r["reward_mean"] for r in recent if r["it"] >= self.started_at]
            if len(rewards) < 2:  # too short to judge: keep training the same arm
                self.last_turn = {"controller": "bandit", "chose": self.current, "kept": "too few iterations to credit"}
                return
            half = len(rewards) // 2
            gain = sum(rewards[half:]) / len(rewards[half:]) - sum(rewards[:half]) / half
            self.gains.append(gain)
            self.pulls[self.current] = self.pulls.get(self.current, 0) + 1
            self.credit[self.current] = self.credit.get(self.current, 0.0) + gain

        untried = [arm for arm in self.arms if arm not in self.pulls]
        if untried:
            choice = untried[0]
        else:
            mean = sum(self.gains) / len(self.gains)
            scale = math.sqrt(sum((g - mean) ** 2 for g in self.gains) / len(self.gains)) or 1.0
            total = sum(self.pulls.values())
            choice = max(self.arms, key=lambda arm: self.credit[arm] / self.pulls[arm] / scale
                         + self.c * math.sqrt(math.log(total) / self.pulls[arm]))
        _must(api("configure", {"optimizer": {"active": self.arms[choice]}}))
        _must(api("commit", {}))
        self.last_turn = {"controller": "bandit", "chose": choice, "credited": self.current, "gain": gain}
        self.current, self.started_at = choice, iteration

    def state(self) -> dict:
        return {"arms": self.arms, "pulls": self.pulls, "credit": self.credit, "gains": self.gains,
                "current": self.current, "started_at": self.started_at}

    def load_state(self, state: dict) -> None:
        for key, value in state.items():
            setattr(self, key, value)
