"""Activation layers and Dropout."""
from __future__ import annotations

from waggle import functional as F
from waggle.nn.module import Module
from waggle.tensor import Tensor


class ReLU(Module):
    """max(x, 0)"""

    def forward(self, x: Tensor) -> Tensor:
        return self.observe("output", F.relu(x))


class Tanh(Module):
    """tanh(x)"""

    def forward(self, x: Tensor) -> Tensor:
        return self.observe("output", F.tanh(x))


class Sigmoid(Module):
    """1 / (1 + e^-x)"""

    def forward(self, x: Tensor) -> Tensor:
        return self.observe("output", F.sigmoid(x))


class GELU(Module):
    """x * Phi(x), see waggle.functional.gelu."""

    def forward(self, x: Tensor) -> Tensor:
        return self.observe("output", F.gelu(x))


class HardTanh(Module):
    """x held between min_val and max_val. Example: ``HardTanh(0.0, 1.0)``"""

    def __init__(self, min_val: float = -1.0, max_val: float = 1.0) -> None:
        super().__init__()
        if min_val > max_val:
            raise ValueError(f"min_val {min_val} is above max_val {max_val}")
        self.min_val, self.max_val = min_val, max_val

    def forward(self, x: Tensor) -> Tensor:
        return self.observe("output", F.hardtanh(x, self.min_val, self.max_val))


class Dropout(Module):
    """Zeroes values at random while training, does nothing after eval()."""

    def __init__(self, p: float = 0.5) -> None:
        super().__init__()
        if not 0 <= p < 1:
            raise ValueError(f"dropout probability must be in [0, 1), not {p}")
        self.p = p

    def forward(self, x: Tensor) -> Tensor:
        return self.observe("output", F.dropout(x, self.p, self.training))
