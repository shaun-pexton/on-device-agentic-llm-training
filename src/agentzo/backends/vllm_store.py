"""CodeStore over the GPTQ layers of a vLLM worker.

Kept free of vLLM imports so the CPU tests can drive it with a stand-in worker. Packing and unpacking go
through the original QES worker helpers (`_iter_gptq_modules`, `_unpack_qweight`, `_pack_qweight`,
`_get_w_bits`).

vLLM repacks GPTQ weights for Marlin at load, so the codes are stored in Marlin's order. ES noise is i.i.d.
and works in that order unchanged. Everything addressed by channel (reading or editing a window, restricting
the search to some channels, reading the scales) goes through `MarlinLayout`, which maps (output channel,
input channel) to the Marlin position. A layer whose shape is not a Marlin layout (only test stand-ins)
supports noise but not channel addressing.
"""
from __future__ import annotations

import torch

from .marlin_layout import MarlinLayout, scale_perms, weight_perm


class WorkerCodeStore:
    layout = "matrix"

    def __init__(self, worker):
        self._worker = worker
        self._modules = dict(worker._iter_gptq_modules())
        self._layouts: dict[str, MarlinLayout | None] = {}
        for name, module in self._modules.items():
            kernel = getattr(getattr(module, "quant_method", None), "kernel", None)
            if kernel is not None and type(kernel).__name__ != "MarlinLinearKernel":
                raise RuntimeError(
                    f"{name} is served by vLLM's {type(kernel).__name__}, not MarlinLinearKernel. Reading and "
                    "writing 4-bit codes here (and in the original QES implementation) assumes Marlin's packing; on Hopper GPUs "
                    "vLLM prefers Machete. Start with VLLM_DISABLED_KERNELS=MacheteLinearKernel.")
            try:
                self._layouts[name] = MarlinLayout.from_packed(
                    tuple(module.qweight.shape), self.bits(name), getattr(module, "g_idx_sort_indices", None))
            except ValueError:
                self._layouts[name] = None
        _check_tables_against_vllm()

    def names(self) -> list[str]:
        return list(self._modules)

    def _layout(self, name: str) -> MarlinLayout:
        layout = self._layouts[name]
        if layout is None:
            raise ValueError(f"{name}: the layer's packed shape is not a Marlin layout, so it cannot be addressed "
                             "by channel")
        return layout

    def shape(self, name: str) -> list[int]:
        """[outputs, inputs] for a Marlin layer; the packed shape for anything else."""
        layout = self._layouts[name]
        return layout.matrix_shape if layout else list(self._modules[name].qweight.shape)

    def index(self, name: str, rows, cols) -> torch.Tensor:
        return self._layout(name).index(rows, cols, device=self._modules[name].qweight.device)

    def mask(self, name: str, row_mask, col_mask) -> torch.Tensor:
        device = self._modules[name].qweight.device
        return self._layout(name).mask(None if row_mask is None else row_mask.to(device),
                                       None if col_mask is None else col_mask.to(device))

    def scales(self, name: str) -> torch.Tensor | None:
        """The layer's quantization scales in checkpoint order, [outputs, groups], or None."""
        scales = getattr(self._modules[name], "scales", None)
        layout = self._layouts[name]
        if scales is None or layout is None or scales.dim() != 2 or scales.shape[1] != layout.size_n:
            return None
        return layout.scales_to_matrix(scales.detach())

    def extra_stats(self, name: str) -> dict:
        """Summary of the layer's quantization scales that does not depend on the kernel's order.

        `scale_spread` is the largest scale over the median; `scale_outlier_frac` is the share of scales
        above three times the median. A few very large scales mean a few channel groups with outlier
        weights, which is where 4-bit rounding hurts most.
        """
        scales = getattr(self._modules[name], "scales", None)
        if scales is None or scales.numel() == 0:
            return {}
        flat = scales.detach().reshape(-1).abs().to(torch.float32)
        median = float(flat.median())
        if median <= 0:
            return {}
        return {"scale_median": median, "scale_spread": float(flat.max()) / median,
                "scale_outlier_frac": float((flat > 3 * median).sum()) / flat.numel()}

    def bits(self, name: str) -> int:
        return self._worker._get_w_bits(self._modules[name])

    def read(self, name: str) -> torch.Tensor:
        return self._worker._unpack_qweight(self._modules[name].qweight, self.bits(name))

    def write(self, name: str, codes: torch.Tensor) -> None:
        qweight = self._modules[name].qweight
        qweight.copy_(self._worker._pack_qweight(codes, qweight.dtype, self.bits(name)))

    def snapshot(self, name: str) -> torch.Tensor:
        return self._modules[name].qweight.clone()

    def load(self, name: str, snap: torch.Tensor) -> None:
        self._modules[name].qweight.copy_(snap)


def _check_tables_against_vllm() -> None:
    """The layout tables are copies of vLLM's; refuse to run if this vLLM computes them differently."""
    try:
        from vllm.model_executor.layers.quantization.utils.marlin_utils import get_scale_perms
        from vllm.model_executor.layers.quantization.utils.marlin_utils_test import get_weight_perm
    except Exception:  # no vLLM (CPU tests), or a vLLM that moved them: the GPU check script still applies
        return
    for bits in (4, 8):
        if not torch.equal(get_weight_perm(bits).to(torch.long), weight_perm(bits)):
            raise RuntimeError(f"this vLLM's Marlin weight order ({bits}-bit) differs from the one agentzo assumes")
    if tuple(map(list, get_scale_perms())) != tuple(map(list, scale_perms())):
        raise RuntimeError("this vLLM's Marlin scale order differs from the one agentzo assumes")
