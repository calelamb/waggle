"""What every optimizer shares."""
from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from waggle.tensor import Tensor


class Optimizer:
    """Holds the parameters and the learning rate `lr`, which schedules may change."""

    def __init__(self, parameters: Iterable[Tensor], lr: float) -> None:
        self.parameters = list(parameters)
        if not self.parameters:
            raise ValueError("the optimizer got no parameters")
        if not all(isinstance(p, Tensor) and p.requires_grad for p in self.parameters):
            raise TypeError("every parameter must be a Tensor that requires a gradient")
        if not lr >= 0:
            raise ValueError(f"the learning rate must be 0 or more, not {lr}")
        self.lr = float(lr)

    def zero_grad(self) -> None:
        for parameter in self.parameters:
            parameter.grad = None


def clip_grad_norm(parameters: Iterable[Tensor], max_norm: float) -> float:
    """Shrink all gradients together so that their length is at most max_norm. Returns the old length."""
    if not max_norm > 0:
        raise ValueError(f"max_norm must be above 0, not {max_norm}")
    with_grad = [p for p in parameters if p.grad is not None]
    norm = float(np.sqrt(sum(float(np.sum(np.square(p.grad, dtype=np.float64))) for p in with_grad)))
    if norm > max_norm:
        for parameter in with_grad:
            parameter.grad = parameter.grad * parameter.dtype.type(max_norm / norm)
    return norm
