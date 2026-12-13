"""Per-arm test accuracy of finished Countdown runs at equal evaluations (mean +- s.d. over seeds).

  python experiments/countdown/compare.py --root WORK/countdown [--shared] [--json OUT]

Runs are the directories <arm>_s<seed> under --root. With `--shared`, the script uses each report's `solved`
string to compute accuracy on the last 1,500 problems, starting at index 700, and refuses a report that does not
cover the run's whole test split. These are the scores reported in the results.
`final` is each run's last test report. Hours count optimizer steps and agent turns, not test reports or the
replay after a resume.
"""
import argparse
import glob
import json
import os
import statistics as st

ARMS = ["none_stock", "none_gptq", "none_planA", "agent_stock", "agent_gptq", "agent_planA"]
N_PROBLEMS, N_TRAIN, SHARED_START = 2200, 200, 700  # training, then validation, then test; shared: 700 on
CHECKPOINTS = list(range(0, 1_000_001, 50_000))


def test_start(run):
    """First test problem of a run: its validation set follows the 200 training problems (200 if unrecorded)."""
    try:
        with open(f"{run}/journal.jsonl") as f:
            settings = json.loads(f.readline()).get("settings", {})
    except (OSError, ValueError):
        settings = {}
    return N_TRAIN + (settings.get("val_n") or 200)


def read(run, shared=False):
    start = test_start(run) if shared else None
    acc, hours, tokens, h, final, turns, failed, length = {}, {}, 0, 0.0, None, 0, 0, None
    for line in open(f"{run}/metrics.jsonl"):
        try:
            r = json.loads(line)
        except ValueError:
            continue  # a line being written
        if r.get("kind") == "es":
            h += (r.get("iteration_s") or 0) / 3600
            length = r.get("tokens_per_eval", length)
        elif r.get("kind") == "agent_turn":
            h += (r.get("seconds") or 0) / 3600
            tokens = r.get("tokens_total", tokens)
            turns += 1
            failed += "failed" in r
        elif r.get("kind") == "report" and r.get("split") == "test":
            e = r.get("evals_es", 0) + r.get("evals_agent", 0)
            if shared:
                if start > SHARED_START or len(r["solved"]) != N_PROBLEMS - start:
                    raise SystemExit(f"{run}: a test report covers {len(r['solved'])} problems from problem {start}; "
                                     f"--shared needs complete reports of a test split that starts by {SHARED_START}")
                solved = r["solved"][SHARED_START - start:]
                r["accuracy"] = solved.count("1") / len(solved)
            final = (e, r["accuracy"], h)
            k = min(CHECKPOINTS, key=lambda c: abs(c - e))
            if abs(k - e) <= 10_000 and k not in acc:
                acc[k], hours[k] = r["accuracy"], h
    return {"acc": acc, "hours": hours, "tokens": tokens, "final": final, "turns": turns, "failed_turns": failed,
            "tokens_per_eval_last": length}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="directory holding the <arm>_s<seed> run directories")
    ap.add_argument("--json")
    ap.add_argument("--shared", action="store_true", help="rescore on the shared 1,500 test problems (700 on)")
    a = ap.parse_args()
    out = {}
    for arm in ARMS:
        runs = sorted(glob.glob(f"{glob.escape(a.root)}/{arm}_s[0-9]"))
        if not runs:
            continue
        data = {os.path.basename(r): read(r, a.shared) for r in runs}
        out[arm] = data
        print(f"\n{arm} ({len(runs)} seeds)")
        for k in CHECKPOINTS:
            vals = [d["acc"][k] for d in data.values() if k in d["acc"]]
            if not vals:
                continue
            hrs = [d["hours"][k] for d in data.values() if k in d["acc"]]
            sd = st.stdev(vals) if len(vals) > 1 else 0.0
            print(f"  {k // 1000:4d}k  acc {100 * st.mean(vals):5.2f} +- {100 * sd:4.2f}  "
                  f"({' '.join(f'{100 * v:.2f}' for v in vals)})  hours {st.mean(hrs):.1f}")
        fin = [d["final"] for d in data.values() if d["final"]]
        sd = st.stdev([f[1] for f in fin]) if len(fin) > 1 else 0.0
        print(f"  final acc {100 * st.mean(f[1] for f in fin):5.2f} +- {100 * sd:4.2f}  "
              f"({' '.join(f'{100 * f[1]:.2f}@{f[0] // 1000}k' for f in fin)})  hours {st.mean(f[2] for f in fin):.1f}")
        print(f"  answer length at the end (tokens per evaluation): "
              f"{' '.join('%.0f' % d['tokens_per_eval_last'] for d in data.values())}")
        if any(d["turns"] for d in data.values()):
            print(f"  agent tokens per run: {st.mean(d['tokens'] for d in data.values()) / 1e6:.2f}M; turns failed: "
                  f"{' '.join('%d/%d' % (d['failed_turns'], d['turns']) for d in data.values())}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f)


if __name__ == "__main__":
    main()
