"""Sample correct Countdown solutions from bf16 Qwen2.5-1.5B-Instruct, for planA's Fisher (fisher.py).

  python quant/planA/gen.py OUT.pt [MIN_CORRECT]

Only the 200 training problems are used, so no test problem informs the bit allocation. After a greedy pass, up to
five rounds of 64 samples per problem at temperature 1 run until MIN_CORRECT (default 200) unique correct solutions
are kept. Output: {"samples": [{"id", "prompt_ids", "out_ids", "reward"}], "n_generated"}.
"""
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))


def main():
    out = sys.argv[1]
    need = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    if os.path.exists(out):
        print("exists", out)
        return
    os.environ.setdefault("VLLM_DISABLE_COMPILE_CACHE", "1")
    from vllm import LLM, SamplingParams
    from agentzo.tasks.countdown import CountdownTask

    llm = LLM(model="Qwen/Qwen2.5-1.5B-Instruct", dtype="bfloat16", gpu_memory_utilization=0.85,
              max_model_len=2048, seed=0, enable_prefix_caching=True)
    task = CountdownTask(llm.get_tokenizer())
    exs = list(task.examples("train"))
    prompts = [task.to_input(e) for e in exs]
    seen, keep = set(), []
    t0 = time.time()
    rounds = [SamplingParams(temperature=0.0, max_tokens=1024, seed=0)] + \
             [SamplingParams(n=64, temperature=1.0, max_tokens=1024, seed=s) for s in range(1, 6)]
    total = 0
    for sp in rounds:
        outs = llm.generate(prompts, sp, use_tqdm=False)
        for e, p, o in zip(exs, prompts, outs):
            for c in o.outputs:
                total += 1
                if (e["id"], c.text) in seen:
                    continue
                seen.add((e["id"], c.text))
                r, ok = task.score(e, c.text)
                if ok:
                    keep.append({"id": e["id"], "prompt_ids": list(p["prompt_token_ids"]),
                                 "out_ids": list(c.token_ids), "reward": r})
        print(f"temp {sp.temperature} n {sp.n}: {total} samples, {len(keep)} correct unique, "
              f"{len({k['id'] for k in keep})} problems, {time.time() - t0:.0f} s", flush=True)
        if len(keep) >= need and sp.temperature > 0:
            break
    torch.save({"samples": keep, "n_generated": total}, out + ".tmp")
    os.replace(out + ".tmp", out)
    print("saved", out, len(keep), flush=True)


if __name__ == "__main__":
    main()
