"""Mezo: training from two losses per step, with no backward pass.

The idea is the two-point random-direction estimate known from zeroth-order optimization
(SPSA). Pick a direction v of +1 and -1, measure the loss at w + eps*v and at w - eps*v, and
the difference tells how steep the loss is along v. The direction is not stored: it is made
again from its seed whenever it is needed, so training needs no memory beyond the weights.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import numpy as np

from waggle.optim.optimizer import Optimizer
from waggle.tensor import Tensor, generator, no_grad


class Mezo(Optimizer):
    """Forward-only optimizer. The closure computes and returns the loss of one batch.

    Example: ``loss = opt.step(lambda: nn.functional.cross_entropy(model(x), y))``
    """

    def __init__(self, parameters: Iterable[Tensor], lr: float = 1e-3, eps: float = 1e-3, seed: int = 0) -> None:
        super().__init__(parameters, lr)
        if not eps > 0:
            raise ValueError(f"eps must be above 0, not {eps}")
        if seed < 0:
            raise ValueError("seed must be 0 or more")
        self.eps, self.seed, self.steps = float(eps), int(seed), 0

    def _direction(self, number: int) -> np.ndarray:
        """The +1/-1 direction of this step for parameter `number`, the same every time."""
        parameter = self.parameters[number]
        source = np.random.default_rng((self.seed, self.steps, number))
        bits = source.integers(0, 2, parameter.shape, dtype=np.int8)
        return (2 * bits - 1).astype(parameter.dtype)

    def _move(self, distance: float) -> None:
        for number, parameter in enumerate(self.parameters):
            step = parameter.dtype.type(distance) * self._direction(number)
            parameter.data = np.asarray(parameter.data + step, dtype=parameter.dtype)

    def step(self, closure: Callable[[], Any]) -> float:
        """Call closure twice, move the weights, and return the mean of the two losses.

        Both calls see the same random numbers, so Dropout drops the same places.
        """
        randomness = generator().bit_generator.state
        offset = 0.0  # how far along the direction the weights are now
        try:
            with no_grad():
                self._move(self.eps)
                offset = self.eps
                above = _value(closure())
                generator().bit_generator.state = randomness
                self._move(-2 * self.eps)
                offset = -self.eps
                below = _value(closure())
            if not np.isfinite(above - below):
                raise FloatingPointError(f"Mezo got losses {above} and {below}; the weights were not changed")
        except BaseException:
            self._move(-offset)
            raise
        slope = (above - below) / (2 * self.eps)
        self._move(self.eps - self.lr * slope)
        self.steps += 1
        return (above + below) / 2


def _value(loss: Any) -> float:
    return loss.item() if isinstance(loss, Tensor) else float(loss)
