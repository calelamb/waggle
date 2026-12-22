"""SGD, Adam and AdamW."""
from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from waggle.optim.optimizer import Optimizer
from waggle.tensor import Tensor


class SGD(Optimizer):
    """Gradient descent with momentum and weight decay. Example: ``SGD(params, lr=0.1, momentum=0.9)``"""

    def __init__(
        self, parameters: Iterable[Tensor], lr: float, momentum: float = 0.0, weight_decay: float = 0.0,
    ) -> None:
        super().__init__(parameters, lr)
        if not 0 <= momentum < 1 or weight_decay < 0:
            raise ValueError("momentum must be in [0, 1) and weight_decay 0 or more")
        self.momentum, self.weight_decay = momentum, weight_decay
        self._velocity: list[np.ndarray | None] = [None] * len(self.parameters)

    def step(self) -> None:
        for number, parameter in enumerate(self.parameters):
            if parameter.grad is None:
                continue
            push = parameter.grad + self.weight_decay * parameter.data
            if self.momentum:
                old = self._velocity[number]
                push = push if old is None else self.momentum * old + push
                self._velocity[number] = push
            parameter.data = (parameter.data - self.lr * push).astype(parameter.dtype)


class Adam(Optimizer):
    """Steps scaled by running means of the gradient and its square. Example: ``Adam(params, lr=1e-3)``

    weight_decay is added to the gradient.
    """

    decoupled = False

    def __init__(
        self, parameters: Iterable[Tensor], lr: float = 1e-3, betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8, weight_decay: float = 0.0,
    ) -> None:
        super().__init__(parameters, lr)
        if not all(0 <= beta < 1 for beta in betas) or eps <= 0 or weight_decay < 0:
            raise ValueError("betas must be in [0, 1), eps above 0 and weight_decay 0 or more")
        self.betas, self.eps, self.weight_decay = betas, eps, weight_decay
        self._state: list[tuple[int, np.ndarray, np.ndarray] | None] = [None] * len(self.parameters)

    def step(self) -> None:
        beta1, beta2 = self.betas
        for number, parameter in enumerate(self.parameters):
            if parameter.grad is None:
                continue
            value, grad = parameter.data, parameter.grad
            if self.decoupled:
                value = value - self.lr * self.weight_decay * value
            else:
                grad = grad + self.weight_decay * value
            count, mean, square = self._state[number] or (0, np.zeros_like(value), np.zeros_like(value))
            count += 1
            mean = beta1 * mean + (1 - beta1) * grad
            square = beta2 * square + (1 - beta2) * grad * grad
            self._state[number] = (count, mean, square)
            scaled = (mean / (1 - beta1**count)) / (np.sqrt(square / (1 - beta2**count)) + self.eps)
            parameter.data = (value - self.lr * scaled).astype(parameter.dtype)


class AdamW(Adam):
    """Adam whose weight decay shrinks the weights directly, apart from the gradient."""

    decoupled = True

    def __init__(
        self, parameters: Iterable[Tensor], lr: float = 1e-3, betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8, weight_decay: float = 0.01,
    ) -> None:
        super().__init__(parameters, lr, betas, eps, weight_decay)
