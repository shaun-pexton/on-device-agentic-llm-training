"""LaMP: personalize the model to one user's history.

The training signal is the likelihood of the user's own records. Each entry in a LaMP questions file contains
a query and the user's earlier records in `profile`. Each record becomes a training example in the benchmark's
query format. For example, a LaMP-2 movie-tagging record has this prompt and target.

    prompt   "Which tag does this movie relate to among the following tags? ... description: <text>"
    target   "<the tag this user gave it>", followed by the tokenizer's end-of-turn token

Records are ordered by date and split in time: the earliest 70% train, the next 15% validation, the rest
test. The user's benchmark queries, later than all records, join the test set when their gold answers are
available. The file has one entry per query, so a user with several queries appears as several entries
with the same history (LaMP-2 time-split dev: 1,410 entries, 809 users, 42 with 40 or more records).

Reward is the mean log-probability per target token; "correct" means greedy decoding would produce exactly
the target and then stop. Both come from one forward pass. For free-text targets (LaMP-4 headlines) exact
match is near zero and only the reward is meaningful.

LaMP-2 has a closed label set (the 15 tags listed in every query), so reports also score every tag as a
continuation and take the most likely (total log-probability, end-of-turn token included), giving LaMP-2's
two metrics, `choice_accuracy` and `macro_f1`. Macro-F1 gives equal weight to each tag that appears in the
gold labels or predictions. A model that always predicts the user's favourite tag gets zero F1 on every other
tag present in the gold labels.
"""
from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

# Per task: the record fields holding the text and the label, the text that precedes the record's text in the
# benchmark's query, and a pattern for the query's label list (None for free-text labels).
SPECS = {
    "LaMP_2": {"text": "description", "label": "tag", "marker": " description: ", "choices": r"tags: \[([^\]]*)\]"},
    "LaMP_4": {"text": "text", "label": "title", "marker": " article: ", "choices": None},
}


def macro_f1(gold: list, predicted: list) -> float:
    """Mean F1 over the labels that occur in `gold` or `predicted` (scikit-learn's default label set)."""
    labels = sorted(set(gold) | set(predicted))
    if not labels:
        return 0.0
    f1 = []
    for label in labels:
        tp = sum(g == label and p == label for g, p in zip(gold, predicted))
        n_pred, n_gold = predicted.count(label), gold.count(label)
        f1.append(0.0 if tp == 0 else 2 * tp / (n_pred + n_gold))
    return sum(f1) / len(f1)


class LampUserTask:
    mode = "loglik"

    def __init__(self, tokenizer, questions_path: str | Path, outputs_path: str | Path | None = None, *,
                 task: str = "LaMP_2", user: str | None = None, min_history: int = 40,
                 train_frac: float = 0.7, val_frac: float = 0.15):
        spec = SPECS[task]
        entries = json.loads(Path(questions_path).read_text())
        if user is None:
            entry = max(entries, key=lambda e: len(e["profile"]))  # the first of the longest histories
        else:
            entry = next((e for e in entries if str(e["id"]) == str(user)), None)
            if entry is None:
                raise ValueError(f"no entry with id {user!r} in {questions_path}")
        self.user = str(entry["id"])
        if spec["marker"] not in entry["input"]:
            raise ValueError(f"{task}: expected {spec['marker']!r} in the query of entry {self.user}")
        instruction = entry["input"].split(spec["marker"])[0] + spec["marker"]
        self.labels = None
        if spec["choices"]:
            found = re.search(spec["choices"], instruction)
            if not found:
                raise ValueError(f"{task}: no label list in the query of entry {self.user}")
            self.labels = [t.strip() for t in found.group(1).split(",") if t.strip()]

        usable = [r for r in entry["profile"] if r.get(spec["text"]) and r.get(spec["label"])]
        if len(usable) < min_history:
            raise ValueError(f"entry {self.user} has {len(usable)} usable records; at least {min_history} are needed")

        def when(record) -> date:  # a split "in time" must not fall back to some other order silently
            try:
                return date.fromisoformat(record["date"])
            except (KeyError, TypeError, ValueError):
                raise ValueError(f"record {record.get('id')} of entry {self.user} has no YYYY-MM-DD date "
                                 f"({record.get('date')!r}), so its history cannot be split in time") from None

        records = sorted(usable, key=when)  # stable: records of one day keep the file's order
        examples = [{"id": f"{self.user}/{r['id']}", "prompt": instruction + r[spec["text"]], "target": r[spec["label"]],
                     "date": r["date"]} for r in records]
        n_train, n_val = int(len(examples) * train_frac), int(len(examples) * val_frac)
        self._splits = {"train": examples[:n_train], "val": examples[n_train:n_train + n_val],
                        "test": examples[n_train + n_val:]}
        # every entry with this history is a query of the same user (the file has one entry per query)
        history = frozenset(str(r["id"]) for r in entry["profile"])
        self.queries = [str(e["id"]) for e in entries if frozenset(str(r["id"]) for r in e["profile"]) == history]
        if outputs_path:
            gold = {str(g["id"]): g["output"] for g in json.loads(Path(outputs_path).read_text())["golds"]}
            by_id = {str(e["id"]): e for e in entries}
            for q in self.queries:
                if q in gold:
                    self._splits["test"].append({"id": f"{q}/query", "prompt": by_id[q]["input"],
                                                 "target": gold[q], "date": None})
        self._tokenizer = tokenizer
        self._requests: dict[str, tuple[list[int], list[int]]] = {}

    def majority_baseline(self) -> dict:
        """Accuracy of always answering with the user's most frequent training label.

        Long histories are often dominated by one label (the longest LaMP-2 history in the time-split
        dev file is 79% "based on a book"), so report this next to any accuracy.
        """
        labels = [e["target"] for e in self._splits["train"]]
        top = max(sorted(set(labels)), key=labels.count)  # ties go to the alphabetically first label
        out = {"label": top, **{split: sum(e["target"] == top for e in examples) / max(1, len(examples))
                                for split, examples in self._splits.items()}}
        if self.labels:
            out["macro_f1"] = {split: macro_f1([e["target"] for e in examples], [top] * len(examples))
                               for split, examples in self._splits.items()}
        return out

    def examples(self, split):
        return self._splits[split]

    def to_input(self, example):
        if example["id"] not in self._requests:
            text = self._tokenizer.apply_chat_template([{"role": "user", "content": example["prompt"]}],
                                                       add_generation_prompt=True, tokenize=False)
            prompt_ids = self._tokenizer(text, add_special_tokens=False)["input_ids"]
            target_ids = list(self._tokenizer(example["target"], add_special_tokens=False)["input_ids"])
            # Ending the target with the end-of-turn token makes "match" mean the label and nothing after
            # it: without it, "comedy" would count as correct for a model about to write "comedy drama".
            stop = getattr(self._tokenizer, "eos_token_id", None)
            if stop is not None:
                target_ids.append(stop)
            self._requests[example["id"]] = (prompt_ids, target_ids)
        return self._requests[example["id"]]

    def choice_inputs(self, example):
        """One scoring request per label (LaMP-2), for the reports' tag-choice metrics; None without a label set."""
        if not self.labels:
            return None
        return [self.to_input({**example, "id": f"{example['id']}#{label}", "target": label}) for label in self.labels]

    def choose(self, requests, outputs):
        """The label whose whole continuation (end-of-turn token included) is most likely."""
        totals = [o["logprob"] * len(t) for (_, t), o in zip(requests, outputs)]
        return self.labels[max(range(len(totals)), key=totals.__getitem__)]

    def choice_metrics(self, examples, predicted):
        gold = [e["target"] for e in examples]
        return {"choice_accuracy": sum(g == p for g, p in zip(gold, predicted)) / max(1, len(gold)),
                "macro_f1": macro_f1(gold, predicted),
                "predicted": [self.labels.index(p) for p in predicted]}

    def score(self, example, output):
        return float(output["logprob"]), bool(output["match"])

    def describe(self, example, output):
        return {"prompt_tail": example["prompt"][-300:], "target": example["target"],
                "logprob_per_token": round(float(output["logprob"]), 3)}
