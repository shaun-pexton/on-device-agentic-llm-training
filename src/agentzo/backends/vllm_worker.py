"""vLLM worker extension that hosts a QESEngine next to the model's weights.

vLLM mixes this class into its worker and refuses any attribute name the worker already has, so
everything added here is prefixed `azo_`. The worker creates its `QESEngine` on the first call to
`azo_call`. Importing this module imports the original QES implementation and vLLM, so it needs a GPU machine.
"""
from __future__ import annotations

import torch

from ..qes import QESEngine
from ..upstream import add_qes_to_path
from .vllm_store import WorkerCodeStore

add_qes_to_path()
from utils_int4.worker_extn_full_precision import BaseESExtension  # noqa: E402  (original QES implementation)


class AzoWorkerExtension(BaseESExtension):
    def azo_call(self, method: str, kwargs: dict):
        engine = self.__dict__.get("_azo_engine")
        if engine is None:
            engine = self.__dict__["_azo_engine"] = QESEngine(WorkerCodeStore(self))
        return getattr(engine, method)(**kwargs)

    def azo_memory(self, reset: bool = False):
        if reset:
            torch.cuda.reset_peak_memory_stats()
        # Reserved by torch's allocator: what the per-process cap limits. The CUDA context and other non-torch
        # memory (a few hundred MB) are outside both the cap and this number. Allocated: live tensors. vLLM's
        # reserved pool holds free blocks left by its start-up profiling, which the optimizer's tensors can reuse
        # unseen in `reserved`; `allocated` sees them.
        return (torch.cuda.memory_reserved(), torch.cuda.max_memory_reserved(),
                torch.cuda.memory_allocated(), torch.cuda.max_memory_allocated())
