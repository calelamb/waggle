"""The numbers of section 4: mult and shift; and the messages of the proof that no sum leaves 22 bits
(section 10, whose bounds are in checks.py)."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .checks import SUM_LIMIT

MAX_SHIFT = 30


class ExportError(ValueError):
    """The model can't be turned into a program; the message says where and what to do."""


def multipliers(ratios: Sequence[float], where: str) -> tuple[int, list[int]]:
    """(shift, mults) with mult / 2^shift close to each ratio, the largest mult being as large as it can."""
    largest = max(ratios)
    if not np.isfinite(largest) or largest <= 0:
        raise ExportError(f"{where}: the scales give the factor {largest}; calibrate with real data")
    for shift in range(MAX_SHIFT, 0, -1):
        if round(largest * (1 << shift)) <= 255:
            mults = [round(r * (1 << shift)) for r in ratios]
            if max(mults) < 1:
                break
            return shift, mults
    raise ExportError(f"{where}: the factor {largest:.3g} from sum to result does not fit into mult and shift; "
                      "the scales of this layer are far apart, calibrate with real data")


def too_large(where: str, worst: int, advice: str) -> ExportError:
    return ExportError(f"{where}: a sum can reach {worst:,}, the runtime allows {SUM_LIMIT:,} (2^22 - 1). {advice}")


def prove(where: str, worst: int, advice: str) -> None:
    if worst > SUM_LIMIT:
        raise too_large(where, worst, advice)
