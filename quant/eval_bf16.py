"""Countdown test accuracy of a plain (bf16) checkpoint with vLLM, matching agentzo's pipeline.

  python quant/eval_bf16.py MODEL_DIR OUT_JSON [N]

Scores the first N test problems (default all: the 1,500 from problem 700 on) with the original QES prompt and reward
(agentzo.tasks.countdown). Greedy decoding, at most 1,024 new tokens, max_model_len 2,048, generation seed 42,
max_num_seqs 256, and prefix caching disabled.
"""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main():
    model, out = sys.argv[1], Path(sys.argv[2])
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 1800
    if out.exists():
        print("exists:", out)
        return
    os.environ.setdefault("VLLM_DISABLE_COMPILE_CACHE", "1")
    import torch
    from vllm import LLM, SamplingParams
    from agentzo.tasks.countdown import CountdownTask

    total = torch.cuda.mem_get_info()[1]
    llm = LLM(model=model, dtype="bfloat16", enable_prefix_caching=False, gpu_memory_utilization=18.5 * 2**30 / total,
              max_model_len=2048, seed=42, max_num_seqs=256)
    task = CountdownTask(llm.get_tokenizer())
    exs = list(task.examples("test"))[:n]
    t0 = time.time()
    outs = llm.generate([task.to_input(e) for e in exs], SamplingParams(temperature=0.0, seed=42, max_tokens=1024),
                        use_tqdm=False)
    texts = [o.outputs[0].text for o in outs]
    scored = [task.score(e, t) for e, t in zip(exs, texts)]
    res = {"model": model, "n": len(exs), "accuracy": sum(c for _, c in scored) / len(exs),
           "reward": sum(r for r, _ in scored) / len(exs),
           "format_frac": sum(r > 0 for r, _ in scored) / len(exs),
           "mean_tokens": sum(len(o.outputs[0].token_ids) for o in outs) / len(exs),
           "seconds": round(time.time() - t0, 1)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res))
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
