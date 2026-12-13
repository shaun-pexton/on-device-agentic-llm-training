"""Pick the LaMP-2 records for planA's Fisher, the LaMP counterpart of planA/gen.py.

  python quant/lamp/samples.py QUESTIONS.json EXCLUDE_IDS OUT.pt [N] [PER_USER]

For Countdown, planA samples correct solutions from the model. For LaMP-2, the user's recorded tag supplies
the likelihood target directly. Each sample is one LaMP-2 record with the prompt and target LampUserTask
trains on, end-of-turn token included.

EXCLUDE_IDS is a comma-separated list of entry ids (the evaluated users). Every entry that shares a history with an
excluded entry is dropped, and so is every record that appears in an excluded history, so the quantizer is built
from other people's data and no evaluated user's record reaches it. Records are taken round-robin over the
remaining users (at most PER_USER each, default 20) until N (default 1600).
Output: {"samples": [{"id", "prompt_ids", "out_ids"}], "n_generated", "users", "excluded"}, the format
planA/fisher.py reads.
"""
import json
import os
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))


def main():
    questions, exclude, out = sys.argv[1], set(sys.argv[2].split(",")), sys.argv[3]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 1600
    per_user = int(sys.argv[5]) if len(sys.argv) > 5 else 20
    if os.path.exists(out):
        print("exists", out)
        return
    from transformers import AutoTokenizer
    from agentzo.tasks.lamp import SPECS

    spec = SPECS["LaMP_2"]
    entries = json.loads(Path(questions).read_text())
    history = {str(e["id"]): frozenset(str(r["id"]) for r in e["profile"]) for e in entries}
    missing = exclude - set(history)
    if missing:
        raise SystemExit(f"no entries {sorted(missing)} in {questions}")
    held = {history[i] for i in exclude}
    held_records = set().union(*held)
    users, seen = [], set()
    for e in entries:
        h = history[str(e["id"])]
        if h in held or h in seen:
            continue
        seen.add(h)
        recs = [r for r in e["profile"] if r.get(spec["text"]) and r.get(spec["label"]) and str(r["id"]) not in held_records]
        if recs:
            users.append((str(e["id"]), e["input"].split(spec["marker"])[0] + spec["marker"], recs))
    rng = random.Random(0)
    for _, _, recs in users:
        rng.shuffle(recs)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    samples, used = [], set()
    for k in range(per_user):  # round-robin so that no single long history dominates
        for uid, instruction, recs in users:
            if len(samples) >= n:
                break
            if k < len(recs) and str(recs[k]["id"]) not in used:
                r = recs[k]
                used.add(str(r["id"]))
                text = tok.apply_chat_template([{"role": "user", "content": instruction + r[spec["text"]]}],
                                               add_generation_prompt=True, tokenize=False)
                prompt_ids = tok(text, add_special_tokens=False)["input_ids"]
                out_ids = list(tok(r[spec["label"]], add_special_tokens=False)["input_ids"]) + [tok.eos_token_id]
                samples.append({"id": f"{uid}/{r['id']}", "prompt_ids": prompt_ids, "out_ids": out_ids})
    torch.save({"samples": samples, "n_generated": len(samples),
                "users": sorted({s["id"].split("/")[0] for s in samples}), "excluded": sorted(exclude)}, out + ".tmp")
    os.replace(out + ".tmp", out)
    print(f"saved {out}: {len(samples)} records from {len({s['id'].split('/')[0] for s in samples})} users "
          f"({len(users)} users available, {len(exclude)} entries excluded)", flush=True)


if __name__ == "__main__":
    main()
