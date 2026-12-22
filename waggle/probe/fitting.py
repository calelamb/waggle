"""Fits  cycles = a + b*outputs + c*terms + d*calls  to measurements.

The same algorithm as `fit` in targets/ti84ce/measure.py: least squares on the relative error, without negative
coefficients.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def fit(rows: Sequence[tuple[int, int, int]], cycles: Sequence[float]) -> tuple[list[float], float, float]:
    """(a, b, c, d), mean and worst relative error. Every entry of `cycles` has to be above zero."""
    y = np.array(cycles, dtype=float)
    if not len(y) or y.min() <= 0:
        raise ValueError("a fit needs measurements above zero")
    x = np.array([(1, *row) for row in rows], dtype=float)
    used = [k for k in range(4) if np.any(x[:, k])]
    while True:
        solved = np.linalg.lstsq(x[:, used] / y[:, None], np.ones(len(y)), rcond=None)[0]
        if solved.min() >= 0 or len(used) == 1:
            break
        del used[int(np.argmin(solved))]
    coefficients = np.zeros(4)
    coefficients[used] = solved
    error = np.abs(x @ coefficients - y) / y
    return [float(v) for v in coefficients], float(error.mean()), float(error.max())
