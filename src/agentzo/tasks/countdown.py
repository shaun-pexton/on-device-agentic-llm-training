"""Countdown uses the prompts, reward function and data from Xu et al.'s QES checkout.

Both implementations train on the first 200 problems. Xu et al. report on all remaining problems.
Here the next N_VAL (500) are the agent's validation set and the remaining 1,500 the held-out test set.
Journals that do not record the validation size used 200 validation and 1,800 test problems (N_VAL_BEFORE).
Every test report records which problems it solved, so `analyze` and `figures` can rescore such a run on
the smaller test set (problems 700 on).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from ..upstream import add_qes_to_path


N_TRAIN = 200
# A check's standard error falls as 1/sqrt(n): 500 problems give 37% less than 200.
N_VAL = 500
N_VAL_BEFORE = 200  # for journals that do not record --val-n


class CountdownTask:
    def __init__(self, tokenizer, data_path: str | Path | None = None, n_train: int = N_TRAIN, n_val: int = N_VAL):
        qes = add_qes_to_path()
        from countdown.countdown_prompts import RESPONSE_PROMPT, SYSTEM_MESSAGE, USER_TEMPLATE
        from countdown.countdown_task import format_reward_function, reward_function

        self._system, self._user, self._prefix = SYSTEM_MESSAGE, USER_TEMPLATE, RESPONSE_PROMPT
        self._reward, self._format_reward = reward_function, format_reward_function
        self._tokenizer = tokenizer
        self._prompts: dict[int, object] = {}
        data = json.loads(Path(data_path or qes / "data" / "countdown.json").read_text())
        if n_val < 1 or n_train + n_val >= len(data):
            raise ValueError(f"{n_val} validation problems do not fit: {len(data)} problems, {n_train} for training")
        self._splits = {"train": data[:n_train], "val": data[n_train:n_train + n_val], "test": data[n_train + n_val:]}

    def examples(self, split):
        return self._splits[split]

    def to_input(self, example):
        if example["id"] not in self._prompts:
            from vllm import TokensPrompt

            text = self._tokenizer.apply_chat_template(
                [{"role": "system", "content": self._system},
                 {"role": "user", "content": self._user.format(numbers=example["numbers"], target=example["target"])}],
                add_generation_prompt=True, tokenize=False)
            self._prompts[example["id"]] = TokensPrompt(prompt_token_ids=self._tokenizer(text)["input_ids"])
        return self._prompts[example["id"]]

    def score(self, example, output):
        # The original QES scorer treats the response as if it had been prefilled with RESPONSE_PROMPT, although the prompt
        # it sends is not. Kept so rewards match the baseline.
        response = self._prefix + output
        answers = re.findall(r"<answer>(.*?)</answer>", response, re.DOTALL)
        if answers and ("**" in answers[-1] or "//" in answers[-1]):
            # The original QES scorer evaluates the answer with eval() and lets `**` and `//` through, so `2**3` counts as
            # correct and a power tower can stall scoring. Neither is a Countdown operation, so only the format
            # reward is given. This is the one place scoring differs from the original QES scorer.
            return 0.1 * float(self._format_reward("<think>" + response)), False
        r = self._reward(response, example["numbers"], example["target"])
        return float(r["reward"]), r["reward_info"]["answer_reward"] > 0

    def features(self, example):
        """What an agent's program may sort or pick training problems by."""
        return {"numbers": list(example["numbers"]), "target": example["target"], "n_numbers": len(example["numbers"])}

    def describe(self, example, output):
        return {"numbers": example["numbers"], "target": example["target"], "response_tail": output[-400:]}
