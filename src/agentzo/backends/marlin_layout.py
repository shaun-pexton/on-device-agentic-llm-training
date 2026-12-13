"""Where each weight of a GPTQ layer lives after vLLM repacks it for the Marlin kernel.

vLLM 0.11.0 repacks every quantized layer of a GPTQ checkpoint for Marlin at load (`ops.gptq_marlin_repack`),
after which the 4-bit codes are no longer in [in, out] order. This module computes the permutation in closed
form, so a weight can be addressed as (output channel, input channel) on the GPU, as on the toy model, without
holding an index of the whole layer.

The layout, as vLLM's reference implementation writes it (`marlin_utils_test.marlin_permute_weights` and
`marlin_weights`, which vLLM's tests check against the CUDA repack):

    W[k, n]        the checkpoint's codes, k = input channel (sorted by g_idx under act-order), n = output channel
    tiles          W viewed as (K/16, 16, N/16, 16) -> (K/16, N/16, 16, 16) -> rows of N*16
    perm           every 1024 consecutive entries of a row (four 16x16 tiles = 64 output channels) are
                   reordered by a fixed table of 1024 (`weight_perm`)
    packing        8 (4-bit) or 4 (8-bit) consecutive entries share one int32

The original QES helper `_unpack_qweight` turns the packed tensor into shape (K/16, N*16/pack, pack), which,
flattened, is the tile rows above. "Native" positions below are flat indices into that tensor.

Quantization scales are reordered separately (`marlin_permute_scales`): within every 64 consecutive
values for grouped scales (every 32 for per-channel scales), by `scale_perms()`.

The tables are copied from vLLM 0.11.0, `quantization/utils/marlin_utils_test.py` and `marlin_utils.py`
(Copyright contributors to the vLLM project, Apache License 2.0: LICENSES/vllm-Apache-2.0.txt). The vLLM code store checks them against vLLM's own at start-up, and
scripts/check_marlin_layout.py checks the whole mapping against a checkpoint on the GPU.
"""
from __future__ import annotations

import torch

TILE = 16
CHUNK = 1024  # entries reordered together: four 16x16 tiles


def weight_perm(bits: int) -> torch.Tensor:
    """Marlin's reorder of each 1024-entry chunk: chunk_after[w] = chunk_before[weight_perm[w]]."""
    perm: list[int] = []
    for i in range(32):
        perm1: list[int] = []
        col = i // 4
        for block in (0, 1):
            for row in (2 * (i % 4), 2 * (i % 4) + 1, 2 * (i % 4 + 4), 2 * (i % 4 + 4) + 1):
                perm1.append(16 * row + col + 8 * block)
        for j in range(4):
            perm.extend(p + 256 * j for p in perm1)
    if bits == 4:
        interleave = [0, 2, 4, 6, 1, 3, 5, 7]
    elif bits == 8:
        interleave = [0, 2, 1, 3]
    else:
        raise ValueError(f"Marlin supports 4 or 8 bits, got {bits}")
    t = torch.tensor(perm, dtype=torch.long).reshape(-1, len(interleave))[:, interleave]
    return t.reshape(-1)


def scale_perms() -> tuple[list[int], list[int]]:
    """(scale_perm, scale_perm_single): the reorder of every 64 grouped scales and of every 32 per-channel scales."""
    scale_perm = [i + 8 * j for i in range(8) for j in range(8)]
    scale_perm_single = [2 * i + j for i in range(4) for j in (0, 1, 8, 9, 16, 17, 24, 25)]
    return scale_perm, scale_perm_single


class MarlinLayout:
    """The Marlin position of every weight of one layer, for a layer with K inputs and N outputs."""

    def __init__(self, size_k: int, size_n: int, bits: int, sort_indices: torch.Tensor | None = None):
        if size_k % TILE or size_n % 64:
            raise ValueError(f"not a Marlin layout: K={size_k} must be a multiple of 16 and N={size_n} of 64")
        self.size_k, self.size_n, self.bits = size_k, size_n, bits
        self.pack = 32 // bits
        perm = weight_perm(bits)
        self._perm = perm
        self._inv_perm = torch.empty_like(perm)
        self._inv_perm[perm] = torch.arange(CHUNK)
        # For each position w within a chunk: which input row of the tile, which tile, which output column.
        self._kk = (perm % 256) // TILE  # 0..15
        self._tile = perm // 256  # 0..3, the tile within the chunk
        self._nn = perm % TILE  # 0..15
        # Act-order: row k_sorted of the repacked layer is checkpoint input channel sort_indices[k_sorted].
        if sort_indices is not None and sort_indices.numel():
            if sort_indices.numel() != size_k:
                raise ValueError("g_idx_sort_indices does not cover the layer's inputs")
            self._sort = sort_indices.to(torch.long).cpu()
            self._unsort = torch.empty_like(self._sort)
            self._unsort[self._sort] = torch.arange(size_k)
        else:
            self._sort = self._unsort = None

    @classmethod
    def from_packed(cls, packed_shape, bits: int, sort_indices=None) -> "MarlinLayout":
        """From the shape of the repacked `qweight`: (K/16, N*16/pack)."""
        rows, cols = packed_shape
        return cls(rows * TILE, cols * (32 // bits) // TILE, bits, sort_indices)

    @property
    def native_shape(self) -> tuple[int, int, int]:
        """The shape returned by the original QES helper `_unpack_qweight`."""
        return self.size_k // TILE, self.size_n * TILE // self.pack, self.pack

    @property
    def matrix_shape(self) -> list[int]:
        """[outputs, inputs], the orientation of a torch Linear weight and of the toy model's codes."""
        return [self.size_n, self.size_k]

    def index(self, rows: tuple[int, int], cols: tuple[int, int], device=None) -> torch.Tensor:
        """Native flat positions of the [rows, cols] window of the [out, in] matrix, shaped like the window."""
        n = torch.arange(rows[0], rows[1], dtype=torch.long)[:, None]
        k = torch.arange(cols[0], cols[1], dtype=torch.long)[None, :]
        if self._unsort is not None:
            k = self._unsort[k]  # the row of the repacked layer that holds input channel k
        a, kk = k // TILE, k % TILE
        t, nn = n // TILE, n % TILE
        within = (t % 4) * 256 + kk * TILE + nn  # position in the chunk before Marlin's reorder
        flat = a * (self.size_n * TILE) + (t // 4) * CHUNK + self._inv_perm[within]
        return flat.to(device) if device is not None else flat

    def mask(self, row_mask: torch.Tensor | None, col_mask: torch.Tensor | None) -> torch.Tensor:
        """Boolean tensor of native shape: True where the weight's output channel is in `row_mask` and its input
        channel is in `col_mask` (None selects every channel). Built by broadcasting, without a full index."""
        device = (row_mask if row_mask is not None else col_mask).device
        n_rows, n_chunks = self.size_k // TILE, self.size_n // 64
        out = torch.ones((n_rows, n_chunks, CHUNK), dtype=torch.bool, device=device)
        if col_mask is not None:
            k = torch.arange(n_rows, device=device)[:, None] * TILE + self._kk.to(device)[None, :]  # (K/16, 1024)
            if self._sort is not None:
                k = self._sort.to(device)[k]
            out &= col_mask[k][:, None, :]
        if row_mask is not None:
            n = (torch.arange(n_chunks, device=device)[:, None] * 4 + self._tile.to(device)[None, :]) * TILE \
                + self._nn.to(device)[None, :]  # (N/64, 1024)
            out &= row_mask[n][None, :, :]
        return out.reshape(self.native_shape)

    def scales_to_matrix(self, scales: torch.Tensor) -> torch.Tensor:
        """Marlin-ordered scales (groups, N) back to checkpoint order, transposed to [N, groups]."""
        scale_perm, scale_perm_single = scale_perms()
        table = scale_perm if scales.shape[0] > 1 else scale_perm_single
        inverse = [0] * len(table)
        for i, p in enumerate(table):
            inverse[p] = i
        flat = scales.reshape(-1, len(table))[:, torch.tensor(inverse, device=scales.device)]
        return flat.reshape(-1, self.size_n).t()

    #### ---- the forward direction, for tests and checks ---- ####

    def to_native(self, w: torch.Tensor) -> torch.Tensor:
        """Codes W[k, n] in checkpoint order -> the native (unpacked Marlin) tensor, as vLLM's reference does."""
        if self._sort is not None:
            w = w[self._sort]
        q = w.reshape(self.size_k // TILE, TILE, self.size_n // TILE, TILE).permute(0, 2, 1, 3)
        q = q.reshape(self.size_k // TILE, self.size_n * TILE)
        q = q.reshape(-1, CHUNK)[:, self._perm.to(q.device)].reshape(q.shape)
        return q.reshape(self.native_shape)
