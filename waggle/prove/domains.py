"""Sets of inputs, always in stored numbers: a Box of ranges, or a list of Points."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import comb

import numpy as np

from waggle.export.graph import LIMITS, DType, Op, Program
from waggle.interp import quantize_input

MOST_POINTS = 5_000_000


def _per_input(program: Program, value: object, what: str) -> list:
    """A tuple has one entry per input; anything else is for the one input, or a number for all."""
    count = len(program.inputs)
    if isinstance(value, tuple):
        if len(value) != count:
            raise ValueError(f"{what}: the program has {count} inputs, got {len(value)}")
        return list(value)
    if count != 1 and np.ndim(value) != 0:
        raise ValueError(f"{what}: give a tuple with one entry for each of the {count} inputs, or one number")
    return [value] * count


def _corner(program: Program, value: object, what: str) -> list[np.ndarray]:
    arrays = []
    for index, entry in zip(program.inputs, _per_input(program, value, what)):
        t = program.tensors[index]
        numbers = np.asarray(entry)
        if numbers.dtype.kind not in "iu":
            raise ValueError(f"{what}: stored numbers are whole, got {numbers.dtype}")
        if numbers.ndim and numbers.shape != t.shape:
            raise ValueError(f"{what}: an input has the shape {t.shape}, got {numbers.shape}")
        low, high = LIMITS[t.dtype]
        if numbers.min() < low or numbers.max() > high:
            raise ValueError(f"{what}: {t.dtype.name} holds {low} to {high}")
        arrays.append(np.array(np.broadcast_to(numbers, t.shape), dtype=np.int64))
    return arrays


def _id_rows(program: Program, index: int) -> int | None:
    """The fewest rows of a table that input `index` picks from, or None if it is no id."""
    a = program.tensors[index]
    rows = [program.tensors[op.inputs[1]].shape[0] for op in program.ops
            if op.code in (Op.EMBED, Op.EMBED_SUM)
            and (program.tensors[op.inputs[0]].kind, program.tensors[op.inputs[0]].offset) == (a.kind, a.offset)]
    return min(rows) if a.dtype == DType.U8 and rows else None


@dataclass(frozen=True)
class Box:
    """Every number of every input between its lowest and highest value.

    lo, hi: a number (for everything), an array (the one input) or a tuple with one of either per input.
    """

    lo: object
    hi: object

    def resolve(self, program: Program) -> tuple[list[np.ndarray], list[np.ndarray]]:
        low, high = _corner(program, self.lo, "lo"), _corner(program, self.hi, "hi")
        if any(np.any(a > b) for a, b in zip(low, high)):
            raise ValueError("lo is above hi: the box is empty")
        return low, high

    @classmethod
    def around(cls, program: Program, x: object, eps: int) -> Box:
        """Every input within `eps` stored steps of x, per number. x is taken as Interpreter.run takes it."""
        if eps < 0 or int(eps) != eps:
            raise ValueError("eps is a whole number of stored steps, 0 or more")
        lows, highs = [], []
        for index, value in zip(program.inputs, _per_input(program, x, "x")):
            t = program.tensors[index]
            numbers = quantize_input(value, t.dtype, t.scale).reshape(t.shape)
            low, high = LIMITS[t.dtype]
            lows.append(np.maximum(numbers - int(eps), low))
            highs.append(np.minimum(numbers + int(eps), high))
        return cls(tuple(lows), tuple(highs))

    @classmethod
    def all(cls, program: Program) -> Box:
        """Every input the device answers: all numbers of the type, ids only as far as their table goes."""
        lows, highs = [], []
        for index in program.inputs:
            low, high = LIMITS[program.tensors[index].dtype]
            rows = _id_rows(program, index)
            lows.append(low)
            highs.append(high if rows is None else min(high, rows - 1))
        return cls(tuple(lows), tuple(highs))


@dataclass(frozen=True, eq=False)
class Points:
    """A finite list of inputs: one array [N, *shape] per input, or one array for a single input."""

    arrays: tuple[np.ndarray, ...]

    def __init__(self, arrays: object) -> None:
        given = arrays if isinstance(arrays, tuple) else (arrays,)
        object.__setattr__(self, "arrays", tuple(np.array(a) for a in given))

    def resolve(self, program: Program) -> list[np.ndarray]:
        if len(self.arrays) != len(program.inputs):
            raise ValueError(f"the program has {len(program.inputs)} inputs, the points {len(self.arrays)}")
        columns = []
        for index, array in zip(program.inputs, self.arrays):
            t = program.tensors[index]
            numbers = quantize_input(array, t.dtype, t.scale)
            if numbers.ndim == 0 or len(numbers) == 0 or numbers.size != len(numbers) * t.count:
                raise ValueError(f"points need the shape [N, {', '.join(map(str, t.shape))}], got {numbers.shape}")
            columns.append(numbers.reshape(len(numbers), *t.shape))
        if len({len(c) for c in columns}) != 1:
            raise ValueError("the inputs hold different numbers of points")
        return columns

    @classmethod
    def flips(cls, x: object, k: int, low: int, high: int) -> Points:
        """Every input that differs from x in at most k places, where each place holds `low` or `high`.
        x itself comes first, then all single flips, then pairs, and so on."""
        base = np.array(x)
        if not np.all((base == low) | (base == high)):
            raise ValueError(f"flips needs an input made of {low} and {high} only")
        if low == high or k < 0:
            raise ValueError("flips needs two different values and k of 0 or more")
        sizes = range(min(k, base.size) + 1)
        count = sum(comb(base.size, n) for n in sizes)
        if count > MOST_POINTS:
            raise ValueError(f"{count:,} points are more than {MOST_POINTS:,}; use a smaller k")
        rows = np.tile(base.ravel(), (count, 1))
        row = 0
        for n in sizes:
            for places in combinations(range(base.size), n):
                at = list(places)
                rows[row, at] = np.where(rows[row, at] == low, high, low)
                row += 1
        return cls(rows.reshape(count, *base.shape))
