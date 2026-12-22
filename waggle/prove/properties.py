"""What should hold for every input. Each property can judge exact runs, and most can judge bounds."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from waggle.export.graph import Program

from .bounds import Bounds, class_tensor


def _check_class(program: Program, c: int) -> None:
    t = program.tensors[class_tensor(program)]
    if t.count != t.shape[-1]:
        raise ValueError(f"the answer is one class per row, not one for the run: the class output is {t.shape}")
    if not 0 <= c < t.count:
        raise ValueError(f"class {c} does not exist, the model has {t.count} classes")


def _can_win(bounds: Bounds, c: int) -> bool:
    """False only if some other class beats c on every input of the box."""
    low, high = bounds.answer[0].ravel(), bounds.answer[1].ravel()
    return bool(np.all(high[c] > low[:c]) and np.all(high[c] >= low[c + 1:]))


@dataclass(frozen=True)
class Class:
    """The answer is c: the first largest number of the class output."""

    c: int

    def check(self, program: Program) -> None:
        _check_class(program, self.c)

    def holds(self, outputs: list[np.ndarray], logits: np.ndarray) -> np.ndarray:
        return logits.reshape(len(logits), -1).argmax(axis=1) == self.c

    def decided(self, bounds: Bounds) -> bool:
        low, high = bounds.answer[0].ravel(), bounds.answer[1].ravel()
        return bool(np.all(low[self.c] > high[:self.c]) and np.all(low[self.c] >= high[self.c + 1:]))


@dataclass(frozen=True)
class Never:
    """The answer is never c."""

    c: int

    def check(self, program: Program) -> None:
        _check_class(program, self.c)

    def holds(self, outputs: list[np.ndarray], logits: np.ndarray) -> np.ndarray:
        return logits.reshape(len(logits), -1).argmax(axis=1) != self.c

    def decided(self, bounds: Bounds) -> bool:
        return not _can_win(bounds, self.c)


@dataclass(frozen=True)
class Range:
    """Every number of output `output` lies in [lo, hi], in stored numbers."""

    lo: int
    hi: int
    output: int = 0

    def check(self, program: Program) -> None:
        if not 0 <= self.output < len(program.outputs):
            raise ValueError(f"output {self.output} does not exist, the model has {len(program.outputs)}")
        if self.lo > self.hi:
            raise ValueError(f"the range {self.lo} to {self.hi} is empty")

    def holds(self, outputs: list[np.ndarray], logits: np.ndarray) -> np.ndarray:
        values = outputs[self.output].reshape(len(logits), -1)
        return np.all((values >= self.lo) & (values <= self.hi), axis=1)

    def decided(self, bounds: Bounds) -> bool:
        low, high = bounds.outputs[self.output]
        return bool(low.min() >= self.lo and high.max() <= self.hi)


@dataclass(frozen=True)
class Where:
    """fn gets the outputs of a batch (an array [N, *shape], or a tuple of them) and returns N bools.
    Bounds can't decide it, so it is proved only by visiting every point."""

    fn: Callable

    def check(self, program: Program) -> None:
        if not callable(self.fn):
            raise ValueError("Where needs a function")

    def holds(self, outputs: list[np.ndarray], logits: np.ndarray) -> np.ndarray:
        result = np.asarray(self.fn(outputs[0] if len(outputs) == 1 else tuple(outputs)))
        if result.shape != (len(logits),) or result.dtype != bool:
            raise ValueError(f"the function of Where has to return {len(logits)} bools, got "
                             f"{result.dtype} {result.shape}")
        return result

    def decided(self, bounds: Bounds) -> bool:
        return False


Property = Class | Never | Range | Where
