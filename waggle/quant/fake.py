"""Rounding in the forward pass that gradients do not notice."""
from __future__ import annotations

import numpy as np

from waggle.tensor import Tensor


def straight_through(tensor: Tensor, values: np.ndarray, passes: np.ndarray | None = None) -> Tensor:
    """`values` forward; backward the gradient goes to `tensor` unchanged (only where `passes`)."""
    rounded = np.asarray(values, dtype=tensor.data.dtype)
    if passes is None:
        return Tensor.from_op(rounded, (tensor,), lambda g: (g,))
    return Tensor.from_op(rounded, (tensor,), lambda g: (g * passes,))


def fake_activation(tensor: Tensor, scale: float) -> Tensor:
    """What an int8 activation of this scale can hold. Values that are cut off get no gradient."""
    steps = tensor.data / scale
    values = np.clip(np.rint(steps), -127, 127) * scale
    return straight_through(tensor, values, np.abs(steps) <= 127.5)
