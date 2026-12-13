import importlib.util
import sys
import types
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture(scope="session")
def upstream():
    """The worker classes from Xu et al.'s QES implementation, importable on a machine without vLLM.

    Besides a top-level `import vllm`, the original implementation uses vLLM only to find GPTQ modules (which
    the tests replace) and to set up a process group (which they never call), so an empty stand-in module is
    enough to import it.
    """
    from agentzo.upstream import add_qes_to_path

    try:
        add_qes_to_path()
    except RuntimeError as e:
        pytest.skip(str(e))
    if importlib.util.find_spec("vllm") is None:  # where vLLM is installed, keep it importable for later tests
        sys.modules.setdefault("vllm", types.ModuleType("vllm"))
    from utils_int4 import worker_extn_full_precision as full
    from utils_int4.worker_extn_seed_replay import SeedReplayESExtension

    class Worker(SeedReplayESExtension):
        """The original QES seed-replay worker over plain CPU tensors instead of a vLLM model."""

        def __init__(self, modules):
            self._mods = modules

        def _iter_gptq_modules(self):
            yield from self._mods.items()

    return SimpleNamespace(full=full, Worker=Worker)


def packed_modules(shapes: dict, seed: int = 0, fill: int | None = None) -> dict:
    """{name: object with a packed int32 `qweight`} with random 4-bit codes, or every code equal to `fill`."""
    gen = torch.Generator().manual_seed(seed)
    out = {}
    for name, shape in shapes.items():
        if fill is None:
            q = (torch.randint(0, 2**32, shape, dtype=torch.int64, generator=gen) - 2**31).to(torch.int32)
        else:
            q = torch.full(shape, sum(fill << (4 * i) for i in range(8)) - (2**32 if fill >= 8 else 0),
                           dtype=torch.int32)
        out[name] = SimpleNamespace(qweight=q)
    return out
