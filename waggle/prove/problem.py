"""One question, with the numbers that may vary laid out in one row: every input, then every free state."""
from __future__ import annotations

from collections.abc import Iterator
from math import prod

import numpy as np

from waggle.export.checks import validate
from waggle.export.graph import LIMITS, Program
from waggle.interp import NUMPY_TYPES

from .batch import run_batch
from .bounds import Analyzer, class_tensor, free_states
from .domains import Box, Points
from .properties import Property

CHUNK = 4096    # points run at one time


class Problem:
    def __init__(self, program: Program, domain: Box | Points, prop: Property, state: str) -> None:
        self.program = validate(program)
        prop.check(self.program)
        self.prop = prop
        states = free_states(self.program, state)
        if isinstance(domain, Points) and state != "fresh":
            raise ValueError('state="any" needs a Box: a list of points has no states to choose from')
        self.tensors = (*self.program.inputs, *states)
        self.shapes = [self.program.tensors[i].shape for i in self.tensors]
        self.sizes = [self.program.tensors[i].count for i in self.tensors]
        self.analyzer = Analyzer(self.program, self.tensors)

    def limits(self, box: Box) -> tuple[np.ndarray, np.ndarray]:
        """The lowest and highest value of every variable number."""
        lows, highs = box.resolve(self.program)
        for index in self.tensors[len(self.program.inputs):]:
            low, high = LIMITS[self.program.tensors[index].dtype]
            lows.append(np.full(self.program.tensors[index].count, low))
            highs.append(np.full(self.program.tensors[index].count, high))
        return (np.concatenate([a.ravel() for a in lows]).astype(np.int64),
                np.concatenate([a.ravel() for a in highs]).astype(np.int64))

    def split(self, rows: np.ndarray) -> list[np.ndarray]:
        """[N, variables] to one array [N, *shape] per tensor."""
        parts = np.split(rows, np.cumsum(self.sizes)[:-1], axis=1)
        return [part.reshape(len(rows), *shape) for part, shape in zip(parts, self.shapes)]

    def place(self, variable: int) -> tuple[int, int]:
        """(which input or state, which number in it) of a variable."""
        for position, size in enumerate(self.sizes):
            if variable < size:
                return position, variable
            variable -= size
        raise IndexError("no such variable")

    def variable(self, position: int, number: int) -> int | None:
        if not (0 <= position < len(self.sizes) and 0 <= number < self.sizes[position]):
            return None
        return sum(self.sizes[:position]) + number

    def decided(self, low: np.ndarray, high: np.ndarray) -> bool:
        """True if bounds alone prove the property on this box."""
        lows, highs = self.split(low[None]), self.split(high[None])
        found = self.analyzer.run([(a[0], b[0]) for a, b in zip(lows, highs)])
        return self.prop.decided(found)

    def run(self, columns: list[np.ndarray]) -> tuple[list[np.ndarray], np.ndarray]:
        """(outputs, class numbers) for the inputs and states of many points."""
        inputs = len(self.program.inputs)
        wanted = (*self.program.outputs, class_tensor(self.program))
        found = run_batch(self.program, columns[:inputs], columns[inputs:], wanted, len(columns[0]))
        return found[:-1], found[-1]

    def first_failure(self, columns: list[np.ndarray]) -> int | None:
        holds = self.prop.holds(*self.run(columns))
        return None if holds.all() else int(np.argmin(holds))

    def answer(self, columns: list[np.ndarray], row: int) -> tuple:
        """(inputs, state, outputs, class answer or None) of one point, as new arrays."""
        point = [c[row:row + 1].copy() for c in columns]
        outputs, logits = self.run(point)
        values = [p[0].astype(NUMPY_TYPES[self.program.tensors[i].dtype]) for p, i in zip(point, self.tensors)]
        inputs = len(self.program.inputs)
        t = self.program.tensors[class_tensor(self.program)]
        answer = int(np.argmax(logits[0])) if t.count == t.shape[-1] else None
        return tuple(values[:inputs]), tuple(values[inputs:]), tuple(o[0] for o in outputs), answer


def volume(low: np.ndarray, high: np.ndarray) -> int:
    """How many points a box has, as a Python integer of any size."""
    return prod(int(w) for w in high - low + 1 if w > 1)


def points_of(low: np.ndarray, high: np.ndarray) -> Iterator[np.ndarray]:
    """Every point of a box in row-major order (the last number runs fastest), a chunk at a time."""
    total = volume(low, high)
    for start in range(0, total, CHUNK):
        rows = np.tile(low, (min(CHUNK, total - start), 1))
        order = np.arange(start, start + len(rows), dtype=np.int64)
        stride = 1
        for v in np.flatnonzero(high > low)[::-1]:
            width = int(high[v] - low[v] + 1)
            rows[:, v] += (order // stride) % width
            stride *= width
        yield rows
