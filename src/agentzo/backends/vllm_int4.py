"""GPU backend: one vLLM engine stands in for one phone. It serves a GPTQ-INT4 checkpoint through Marlin or,
with AzoMixedWorkerExtension (vllm_mixed.py), a mixed-bit checkpoint's bf16 export.

The backend runs one vLLM engine in the training process and evaluates population members one at a time. This
lets the runtime measure and cap the memory that PyTorch reserves.
"""
from __future__ import annotations

import os

from ..runtime import GIB, Backend, MemoryBudgetExceeded
from .scoring import target_logprobs


class VLLMInt4Backend(Backend):
    def __init__(self, model: str, *, budget_bytes: int = 5 * GIB, es_headroom_bytes: int = int(1.5 * GIB),
                 max_tokens: int = 1024, max_model_len: int = 2048, max_num_seqs: int | None = None,
                 gen_seed: int = 42,
                 worker_extension_cls: str = "agentzo.backends.vllm_worker.AzoWorkerExtension"):
        """
        max_num_seqs  sequences vLLM handles at once. None keeps vLLM 0.11.0's default: 256 on an A100,
                      1,024 on other GPUs with 70 GiB or more (H100, RTX PRO 6000), where warming the
                      sampler (vocabulary-sized tensors per sequence) does not fit a 5 GiB budget, so pass
                      256 there. Generation is not bit-repeatable across batch sizes: give every arm of a
                      comparison the same value.
        """
        # Keep the engine in this process so torch's CUDA statistics cover the whole run.
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        # On Hopper GPUs (H100 and similar) vLLM would pick its Machete kernel, which packs weights
        # differently from Marlin. QES reads and writes the integer codes in Marlin's packing, so rule Machete out.
        disabled = set(filter(None, os.environ.get("VLLM_DISABLED_KERNELS", "").split(",")))
        os.environ["VLLM_DISABLED_KERNELS"] = ",".join(sorted(disabled | {"MacheteLinearKernel"}))
        # vLLM's on-disk compile cache is keyed by its configuration but not by the GPU's SM count, which the
        # compiled graph depends on: a graph cached on one GPU fails at start-up on another with a different
        # count ("expected size 128==94"). The run scripts under experiments/ give each GPU its own cache
        # (VLLM_CACHE_ROOT); a run without one disables the cache and compiles afresh (about 20 s).
        if "VLLM_CACHE_ROOT" not in os.environ:
            os.environ.setdefault("VLLM_DISABLE_COMPILE_CACHE", "1")
        import torch
        from vllm import LLM, SamplingParams

        # vLLM sizes its KV cache to fill `gpu_memory_utilization` of the card. Give it the budget minus
        # room for what the optimizer allocates on top (restore copies, noise, update temporaries).
        total = torch.cuda.mem_get_info()[1]
        fraction = (budget_bytes - es_headroom_bytes) / total
        if not 0 < fraction <= 1:
            raise ValueError(f"budget {budget_bytes / GIB:.1f} GiB minus headroom {es_headroom_bytes / GIB:.1f} GiB "
                             f"does not fit a {total / GIB:.1f} GiB GPU")
        # Hard cap on what torch's allocator may reserve: an allocation past the budget fails. The CUDA
        # context and other non-torch memory are not covered.
        torch.cuda.set_per_process_memory_fraction(min(1.0, budget_bytes / total))
        self.llm = LLM(
            model=model,
            worker_extension_cls=worker_extension_cls,
            enable_prefix_caching=False,  # the weights change between calls; cached prefixes would be stale
            gpu_memory_utilization=fraction,
            max_model_len=max_model_len,
            seed=gen_seed,
            **({} if max_num_seqs is None else {"max_num_seqs": max_num_seqs}),
        )
        self.sampling = SamplingParams(temperature=0.0, seed=gen_seed, max_tokens=max_tokens)
        self.tokenizer = self.llm.get_tokenizer()

    def _within_budget(self, fn):
        import torch

        try:
            return fn()
        except torch.cuda.OutOfMemoryError as e:
            raise MemoryBudgetExceeded(f"out of memory under the per-process cap: {e}") from e

    def engine(self, method, **kwargs):
        return self._within_budget(lambda: self.llm.collective_rpc("azo_call", args=(method, kwargs))[0])

    def run(self, inputs):
        outputs = self._within_budget(lambda: self.llm.generate(inputs, self.sampling, use_tqdm=False))
        texts = [o.outputs[0].text for o in outputs]
        return texts, sum(len(o.outputs[0].token_ids) for o in outputs)

    def loglik(self, requests):
        """One forward pass per (prompt ids, target ids): the target is appended to the prompt and scored."""
        from vllm import SamplingParams, TokensPrompt

        prompts = [TokensPrompt(prompt_token_ids=list(p) + list(t)) for p, t in requests]
        # prompt_logprobs=1 returns, for every prompt position, the top token and the token actually there
        params = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=1)
        outputs = self._within_budget(lambda: self.llm.generate(prompts, params, use_tqdm=False))
        scored = [target_logprobs(o.prompt_logprobs, list(p) + list(t), len(t)) for o, (p, t) in zip(outputs, requests)]
        return scored, sum(len(p) + len(t) for p, t in requests)

    def memory(self):
        current, peak = self.llm.collective_rpc("azo_memory")[0][:2]
        return int(current), int(peak)

    def allocated(self):
        current, peak = self.llm.collective_rpc("azo_memory")[0][2:4]
        return int(current), int(peak)

    def reset_peak(self):
        self.llm.collective_rpc("azo_memory", kwargs={"reset": True})

    def device(self):
        import torch

        p = torch.cuda.get_device_properties(torch.cuda.current_device())
        return f"{p.name}, {p.multi_processor_count} SMs, torch {torch.__version__}"
