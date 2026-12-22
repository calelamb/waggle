"""Observers watch activations and say which scale they need."""
from __future__ import annotations

import numpy as np


class _Observer:
    """Keeps a moving average of one number per batch. `amax` is None until something was seen."""

    def __init__(self, momentum: float = 0.1) -> None:
        if not 0 < momentum <= 1:
            raise ValueError(f"momentum must be in (0, 1], not {momentum}")
        self.momentum = momentum
        self.amax: float | None = None

    def measure(self, sizes: np.ndarray) -> float:
        raise NotImplementedError

    def update(self, values: np.ndarray) -> None:
        sizes = np.abs(np.asarray(values))
        if not sizes.size:
            return
        seen = float(self.measure(sizes))
        if not np.isfinite(seen):
            raise ValueError("an activation contains NaN or infinity")
        self.amax = seen if self.amax is None else self.amax + self.momentum * (seen - self.amax)

    def reset(self) -> None:
        self.amax = None

    @property
    def scale(self) -> float | None:
        """The int8 scale: real value = scale times stored number."""
        if self.amax is None:
            return None
        return self.amax / 127 if self.amax > 0 else 1 / 127


class MovingMaxObserver(_Observer):
    """The moving average of the largest size in each batch."""

    def measure(self, sizes: np.ndarray) -> float:
        return float(sizes.max())


class PercentileObserver(_Observer):
    """Like MovingMaxObserver, but the rarest large values are cut off."""

    def __init__(self, percentile: float = 99.9, momentum: float = 0.1) -> None:
        super().__init__(momentum)
        if not 0 < percentile <= 100:
            raise ValueError(f"percentile must be in (0, 100], not {percentile}")
        self.percentile = percentile

    def measure(self, sizes: np.ndarray) -> float:
        cut = float(np.percentile(sizes, self.percentile))
        return cut if cut > 0 else float(sizes.max())


class FixedObserver(_Observer):
    """A range that is known before training, for example 1 behind tanh."""

    def __init__(self, amax: float) -> None:
        super().__init__()
        self.amax = float(amax)

    def measure(self, sizes: np.ndarray) -> float:
        return self.amax if self.amax is not None else 0.0

    def update(self, values: np.ndarray) -> None:
        return None

    def reset(self) -> None:
        return None
