"""A tiny 4-bit MLP on the CPU, for tests and for prototyping agent policies without a GPU.

The student starts with a noisy, quantized copy of the full-precision teacher's weights and learns to predict
the teacher's labels. The reward is the log-probability of the right label, like LaMP's likelihood.
"""
from __future__ import annotations

import torch

from ..qes import DictStore, QESEngine
from ..runtime import Backend, ESConfig

# Settings at which the toy visibly learns. ESConfig uses the original QES settings for a 1.5B model.
# They barely move a model this small.
TOY_CONFIG = ESConfig(sigma=0.2, alpha=0.01, population=16)


class ToyBackend(Backend):
    def __init__(self, seed: int = 0, dims: tuple[int, ...] = (32, 64, 64, 64, 8), bits: int = 4,
                 damage: float = 0.6):
        gen = torch.Generator().manual_seed(seed)
        self.bits = bits
        offset = 1 << (bits - 1)
        self.teacher, self.scales, codes = [], {}, {}
        for i, (d_in, d_out) in enumerate(zip(dims[:-1], dims[1:])):
            w = torch.randn(d_out, d_in, generator=gen) / d_in**0.5
            self.teacher.append(w)
            start = w + damage * w.std() * torch.randn(w.shape, generator=gen)
            scale = start.abs().max() / (offset - 1)
            name = f"layers.{i}.weight"
            self.scales[name] = scale
            codes[name] = torch.clamp(torch.round(start / scale) + offset, 0, (1 << bits) - 1).to(torch.uint8)
        self.codes = codes
        self._offset = offset
        self._engine = QESEngine(DictStore(codes, bits))
        self._peak = 0

    def engine(self, method, **kwargs):
        return getattr(self._engine, method)(**kwargs)

    @staticmethod
    def _forward(weights, x):
        for w in weights[:-1]:
            x = torch.relu(x @ w.T)
        return torch.log_softmax(x @ weights[-1].T, dim=-1)

    def teacher_labels(self, x: torch.Tensor) -> torch.Tensor:
        return self._forward(self.teacher, x).argmax(-1)

    @torch.no_grad()
    def run(self, inputs):
        weights = [(c.float() - self._offset) * self.scales[n] for n, c in self.codes.items()]
        self._peak = max(self._peak, self._bytes())
        return list(self._forward(weights, torch.stack(inputs))), 0

    def _bytes(self) -> int:
        live = list(self.codes.values()) + list((self._engine._perturbed or {}).values()) \
            + list(self._engine._txn.values())
        return sum(t.numel() * t.element_size() for t in live)

    def memory(self):
        # Counts bytes for weight codes, restore copies, and undo copies. Excludes temporary optimizer tensors.
        current = self._bytes()
        self._peak = max(self._peak, current)
        return current, self._peak

    def reset_peak(self):
        self._peak = 0

    def device(self):
        return "cpu"


class ToyTask:
    def __init__(self, backend: ToyBackend, seed: int = 0, sizes=(256, 256, 1024)):
        gen = torch.Generator().manual_seed(seed + 1)
        d_in = backend.teacher[0].shape[1]
        self._splits = {}
        for split, n in zip(("train", "val", "test"), sizes):
            x = torch.randn(n, d_in, generator=gen)
            self._splits[split] = list(zip(x, backend.teacher_labels(x).tolist()))

    def examples(self, split):
        return self._splits[split]

    def to_input(self, example):
        return example[0]

    def score(self, example, output):
        label = example[1]
        return float(output[label]), int(output.argmax()) == label

    def describe(self, example, output):
        return {"label": example[1], "predicted": int(output.argmax()), "logprob_of_label": float(output[example[1]])}


def make_toy(seed: int = 0, **kwargs) -> tuple[ToyBackend, ToyTask]:
    backend = ToyBackend(seed=seed, **kwargs)
    return backend, ToyTask(backend, seed=seed)
