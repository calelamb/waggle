"""Linear, Embedding, EmbeddingSum and Flatten."""
from __future__ import annotations

from typing import Any

import numpy as np

from waggle import functional as F
from waggle.nn.module import Module, Parameter
from waggle.tensor import Tensor, generator


def uniform(shape: tuple[int, ...], fan_in: int) -> Parameter:
    """Uniform within +-1/sqrt(fan_in), so that sums start at a sensible size."""
    if min(shape) < 1:
        raise ValueError(f"layer sizes must be at least 1, not {shape}")
    bound = 1 / np.sqrt(fan_in)
    return Parameter(generator().uniform(-bound, bound, shape))


class Linear(Module):
    """x [..., in] to [..., out]. weight [out, in], bias [out]. Example: ``Linear(35, 24)``"""

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.weight = uniform((out_features, in_features), in_features)
        self.bias = uniform((out_features,), in_features) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim == 0 or x.shape[-1] != self.in_features:
            raise ValueError(f"Linear expects {self.in_features} values per row, the input is {x.shape}")
        return self.observe("output", F.linear(x, self.weight_for_use(), self.bias))


class _Table(Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, deviation: float) -> None:
        super().__init__()
        if min(num_embeddings, embedding_dim) < 1:
            raise ValueError("an embedding needs at least one row and one column")
        self.num_embeddings, self.embedding_dim = num_embeddings, embedding_dim
        self.weight = Parameter(generator().normal(0.0, deviation, (num_embeddings, embedding_dim)))


class Embedding(_Table):
    """Rows of a table: ids [...] to [..., dim]. Example: ``Embedding(64, 16)``"""

    def __init__(self, num_embeddings: int, embedding_dim: int) -> None:
        super().__init__(num_embeddings, embedding_dim, deviation=1.0)

    def forward(self, ids: Any) -> Tensor:
        return self.observe("output", F.embedding(ids, self.weight_for_use()))


class EmbeddingSum(_Table):
    """The sum of the rows of the ids: [..., t] to [..., dim]. Example: ``EmbeddingSum(256, 32)``"""

    def __init__(self, num_embeddings: int, embedding_dim: int) -> None:
        super().__init__(num_embeddings, embedding_dim, deviation=0.3)

    def forward(self, ids: Any) -> Tensor:
        return self.observe("output", F.embedding_sum(ids, self.weight_for_use()))


class Flatten(Module):
    """Everything after the batch in one row."""

    def forward(self, x: Tensor) -> Tensor:
        return self.observe("output", x.reshape((x.shape[0], int(np.prod(x.shape[1:])))))
