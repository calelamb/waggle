"""Self attention over a sequence [batch, time, dim]."""
from __future__ import annotations

import numpy as np

from waggle import functional as F
from waggle.nn.linear import Linear
from waggle.nn.module import Module
from waggle.tensor import Tensor


class SelfAttention(Module):
    """Every place looks at all places (or, with causal=True, only at itself and earlier ones).

    query, key and value are Linear(dim, dim); with more than one head (or projection=True) the
    joined heads pass through a fourth Linear, `out`.

    Example: ``SelfAttention(16, heads=2, causal=True)(x)``
    """

    def __init__(self, dim: int, heads: int = 1, causal: bool = False, projection: bool | None = None) -> None:
        super().__init__()
        if heads < 1 or dim % heads:
            raise ValueError(f"heads must divide dim: {dim} values, {heads} heads")
        self.dim, self.heads, self.causal = dim, heads, causal
        self.query = Linear(dim, dim)
        self.key = Linear(dim, dim)
        self.value = Linear(dim, dim)
        self.out = Linear(dim, dim) if (heads > 1 if projection is None else projection) else None

    def _split(self, x: Tensor) -> Tensor:
        """[batch, time, dim] to [batch, heads, time, dim / heads]."""
        batch, time, _ = x.shape
        return x.reshape((batch, time, self.heads, self.dim // self.heads)).permute(0, 2, 1, 3)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 3 or x.shape[2] != self.dim:
            raise ValueError(f"SelfAttention expects [batch, time, {self.dim}], not {x.shape}")
        query, key, value = (self._split(layer(x)) for layer in (self.query, self.key, self.value))
        scale = 1 / np.sqrt(self.dim // self.heads).item()
        scores = self.observe("scores", (query @ key.transpose()) * scale)
        if self.causal:
            scores = scores + _future_mask(x.shape[1], scores.dtype)
        weights = self.observe("attention", F.softmax(scores, -1))
        mixed = (weights @ value).permute(0, 2, 1, 3).reshape(x.shape)
        if self.out is not None:
            mixed = self.out(self.observe("mixed", mixed))
        return self.observe("output", mixed)


def _future_mask(time: int, dtype: np.dtype) -> Tensor:
    """0 where place i may look at place j, a huge negative number where it may not."""
    mask = np.triu(np.full((time, time), -1e9), k=1)
    return Tensor(mask, dtype=dtype)
