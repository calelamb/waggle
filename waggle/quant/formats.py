"""The integer formats of weights: one symmetric scale for a whole weight."""
from __future__ import annotations

import numpy as np

# The largest stored number of each format.
WEIGHT_LEVELS = {"int8": 127, "int4": 7, "ternary": 1}

# How far the largest int4 value may be cut off, as parts of the largest weight.
_INT4_CLIPS = np.linspace(1.0, 0.5, 11)


def _round_to(values: np.ndarray, scale: float, top: int) -> np.ndarray:
    return np.clip(np.rint(values / scale), -top, top).astype(np.int64)


def _ternary_scale(values: np.ndarray) -> float:
    """The scale with the smallest squared error. With the k largest at +-s, the best s is their mean."""
    sizes = np.sort(np.abs(values).ravel())[::-1]
    sums = np.cumsum(sizes)
    counts = np.arange(1, sizes.size + 1)
    best = int(np.argmax(sums**2 / counts))  # this is how much of the squared error goes away
    return float(sums[best] / counts[best])


def _int4_scale(values: np.ndarray, largest: float) -> float:
    """Of a few ways to cut off the largest weights, the one with the smallest squared error."""
    scales = _INT4_CLIPS * largest / 7
    errors = [np.sum((_round_to(values, s, 7) * s - values) ** 2) for s in scales]
    return float(scales[int(np.argmin(errors))])


def quantize_weight(weight: np.ndarray, kind: str) -> tuple[np.ndarray, float]:
    """(whole numbers, scale) with weight close to whole numbers times scale.

    The ternary threshold is half the scale: everything below it becomes 0.
    """
    if kind not in WEIGHT_LEVELS:
        raise ValueError(f"weights must be one of {', '.join(WEIGHT_LEVELS)}, not {kind!r}")
    values = np.asarray(weight, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("a weight contains NaN or infinity")
    largest = float(np.abs(values).max(initial=0.0))
    if largest == 0:
        return np.zeros(values.shape, dtype=np.int64), 1.0
    if kind == "ternary":
        scale = _ternary_scale(values)
    elif kind == "int4":
        scale = _int4_scale(values, largest)
    else:
        scale = largest / 127
    return _round_to(values, scale, WEIGHT_LEVELS[kind]), scale
