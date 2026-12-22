"""Finite-difference check of gradients, in float64."""
from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from waggle.tensor import Tensor, no_grad

STEP = 1e-6


def numerical(fn: Callable[[], Tensor], leaf: Tensor, weights: np.ndarray) -> np.ndarray:
    """Central differences of sum(fn() * weights) with respect to every entry of leaf."""
    original = leaf.data
    grad = np.zeros_like(original)
    with no_grad():
        for index in np.ndindex(original.shape):
            values = []
            for sign in (1.0, -1.0):
                moved = original.copy()
                moved[index] += sign * STEP
                leaf.data = moved
                values.append(float(np.sum(fn().data * weights)))
            grad[index] = (values[0] - values[1]) / (2 * STEP)
    leaf.data = original
    return grad


def check(fn: Callable[[], Tensor], leaves: Sequence[Tensor], tol: float = 1e-5) -> None:
    """Raise AssertionError if backward() and finite differences disagree for any leaf."""
    for leaf in leaves:
        assert leaf.data.dtype == np.float64, "gradient checks need float64 leaves"
        leaf.grad = None
    out = fn()
    weights = np.random.default_rng(7).uniform(0.5, 1.5, out.shape)
    out.backward(weights)
    for number, leaf in enumerate(leaves):
        assert leaf.grad is not None, f"leaf {number} got no gradient"
        expected = numerical(fn, leaf, weights)
        error = np.max(np.abs(leaf.grad - expected), initial=0.0)
        scale = max(1.0, float(np.max(np.abs(expected), initial=0.0)))
        assert error <= tol * scale, f"leaf {number}: gradient differs by {error:.2e}"


def leaf64(shape: tuple[int, ...], seed: int, low: float = -1.0, high: float = 1.0) -> Tensor:
    """A random float64 leaf that wants a gradient."""
    values = np.random.default_rng(seed).uniform(low, high, shape)
    return Tensor(values, requires_grad=True, dtype=np.float64)
