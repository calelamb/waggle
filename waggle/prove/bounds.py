"""The lowest and highest whole number every tensor can hold, for all inputs in a box.

Sound: a run with an input inside the box stays inside the bounds. Exact where it matters for the
search: an operation whose inputs are all single numbers is computed with the interpreter's own kernel,
so on a box of one point the bounds are the run.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from waggle import interp
from waggle.export.checks import validate
from waggle.export.graph import LIMITS, Kind, Op, Operation, Program, unpack
from waggle.interp import requant, round_shift

from .domains import Box
from .kernels import check_ids, conv_sums, pool_values
from .memory import Interval, IntervalMemory, reads_unwritten_arena


def _monotone(op: Operation, x: list[Interval]) -> Interval:
    """For kernels that never go down when an input goes up, and whose other inputs are constants."""
    kernel = interp.KERNELS[op.code]
    return kernel(op, [a[0] for a in x]), kernel(op, [a[1] for a in x])


def _weighted(a: Interval, w: np.ndarray, sums: Callable) -> Interval:
    """Lower and upper sums: a positive weight takes the low input for the low sum, a negative one the high."""
    positive, negative = np.maximum(w, 0), np.minimum(w, 0)
    return sums(a[0], positive) + sums(a[1], negative), sums(a[1], positive) + sums(a[0], negative)


def _linear(op: Operation, x: list[Interval]) -> Interval:
    low, high = _weighted(x[0], x[1][0], lambda a, w: a @ w.T)
    bias = x[2][0] if len(x) > 2 else 0
    return requant(low + bias, op), requant(high + bias, op)


def _conv(op: Operation, x: list[Interval]) -> Interval:
    low, high = _weighted(x[0], x[1][0], lambda a, w: conv_sums(a[None], w, op)[0])
    bias = x[2][0] if len(x) > 2 else 0
    return requant(low + bias, op), requant(high + bias, op)


def _rows(ids: Interval, table: Interval) -> Interval:
    """For every id the smallest and largest entry over the rows it can name."""
    count = len(table[0])
    index = np.arange(count)[None, :]
    reach = ((index >= ids[0][:, None]) & (index <= ids[1][:, None]))[:, :, None]
    far = np.iinfo(np.int64).max
    return (np.where(reach, table[0][None], far).min(axis=1),
            np.where(reach, table[1][None], -far).max(axis=1))


def _embed(op: Operation, x: list[Interval]) -> Interval:
    low, high = _rows(x[0], x[1])
    if op.code == Op.EMBED:
        return low, high
    return requant(low.sum(axis=0), op), requant(high.sum(axis=0), op)


def _lut(op: Operation, x: list[Interval]) -> Interval:
    a, table = x[0], x[1]
    low, high = _rows(((a[0] + 128).ravel(), (a[1] + 128).ravel()), (table[0][:, None], table[1][:, None]))
    return low.reshape(a[0].shape), high.reshape(a[0].shape)


def _add(op: Operation, x: list[Interval]) -> Interval:
    a, b = x
    return (round_shift(a[0] * op.mult + b[0] * op.params[0], op),
            round_shift(a[1] * op.mult + b[1] * op.params[0], op))


def _corners(a: Interval, b: Interval) -> Interval:
    products = np.stack([np.multiply(i, j) for i in a for j in b])
    return products.min(axis=0), products.max(axis=0)


def _mul(op: Operation, x: list[Interval]) -> Interval:
    low, high = _corners(x[0], x[1])
    return requant(low, op), requant(high, op)


def _concat(op: Operation, x: list[Interval]) -> Interval:
    return (np.concatenate([a[0] for a in x], axis=-1), np.concatenate([a[1] for a in x], axis=-1))


def _products(op: Operation, x: list[Interval]) -> Interval:
    """MATMUL [m,k]x[n,k] and WSUM [m,n]x[n,d]: corners of every term, then the sums."""
    a, b = x
    if op.code == Op.MATMUL:
        first, second, axis = (lambda v: v[:, None, :]), (lambda v: v[None, :, :]), 2
    else:
        first, second, axis = (lambda v: v[:, :, None]), (lambda v: v[None, :, :]), 1
    low, high = _corners((first(a[0]), first(a[1])), (second(b[0]), second(b[1])))
    return requant(low.sum(axis=axis), op), requant(high.sum(axis=axis), op)


def _pool(op: Operation, x: list[Interval]) -> Interval:
    low, high = (pool_values(x[0][i][None], op)[0] for i in (0, 1))
    return (low, high) if op.code == Op.MAXPOOL2D else (requant(low, op), requant(high, op))


def _softmax(op: Operation, x: list[Interval]) -> Interval:
    return np.zeros_like(x[0][0]), np.full_like(x[0][0], 127)


def _argmax(op: Operation, x: list[Interval]) -> Interval:
    """The first and last place that can hold the first largest number."""
    low, high = np.atleast_2d(x[0][0]), np.atleast_2d(x[0][1])
    size = low.shape[1]
    before = np.arange(size)[None, :] < np.arange(size)[:, None]    # [j, k]: k comes before j
    beats = np.where(before[None], high[:, :, None] > low[:, None, :], high[:, :, None] >= low[:, None, :])
    possible = beats.all(axis=2)
    return possible.argmax(axis=1), size - 1 - possible[:, ::-1].argmax(axis=1)


def _requant(op: Operation, x: list[Interval]) -> Interval:
    return _monotone(op, x)


TRANSFER: dict[Op, Callable[[Operation, list[Interval]], Interval]] = {
    Op.LINEAR: _linear, Op.EMBED: _embed, Op.EMBED_SUM: _embed, Op.LUT: _lut, Op.ADD: _add, Op.MUL: _mul,
    Op.CONCAT: _concat, Op.CONV2D: _conv, Op.DWCONV2D: _conv, Op.MAXPOOL2D: _pool, Op.AVGPOOL2D: _pool,
    Op.MATMUL: _products, Op.SOFTMAX: _softmax, Op.WSUM: _products, Op.ARGMAX: _argmax,
    Op.REQUANT: _requant,
}


def _operation(op: Operation, x: list[Interval]) -> Interval:
    if op.code in (Op.EMBED, Op.EMBED_SUM):
        largest, rows = int(x[0][1].max()), len(x[1][0])
        if largest >= rows:    # the device would stop with WGL_E_ID instead of answering
            check_ids(largest, rows)
    if all(np.array_equal(low, high) for low, high in x):
        values = interp.KERNELS[op.code](op, [low for low, _ in x])
        return values, values
    return TRANSFER[op.code](op, x)


@dataclass(frozen=True)
class Bounds:
    """steps[k]: (low, high) of the output of operation k. outputs: of the program's outputs after the
    run. answer: of the numbers whose first largest is the answer."""

    steps: tuple[Interval, ...]
    seen: dict[int, Interval]
    outputs: tuple[Interval, ...]
    answer: Interval

    def tensor(self, index: int) -> Interval:
        """Over every time tensor `index` was written or read."""
        return self.seen[index]


def class_tensor(program: Program) -> int:
    """The tensor whose first largest number is the answer (DESIGN.md, section 14)."""
    last = program.ops[-1] if program.ops else None
    return last.inputs[0] if last is not None and last.code == Op.ARGMAX else program.outputs[0]


class Analyzer:
    """Bounds for one program and one way of treating its state, many boxes."""

    def __init__(self, program: Program, variables: Sequence[int]) -> None:
        """variables: the tensors that the caller gives intervals for, inputs first, then free states."""
        self.program = validate(program)
        self.variables = tuple(variables)
        self.constants = {}
        for index, t in enumerate(program.tensors):
            if t.kind == Kind.WEIGHTS:
                values = unpack(program.weights[t.offset:t.offset + t.nbytes], t.dtype, t.shape)
                self.constants[index] = (values, values)

    def run(self, intervals: Sequence[Interval]) -> Bounds:
        memory = IntervalMemory(self.program, self.constants)
        seen: dict[int, Interval] = {}

        def note(index: int, value: Interval) -> Interval:
            old = seen.get(index, value)
            seen[index] = (np.minimum(old[0], value[0]), np.maximum(old[1], value[1]))
            return value

        for index, value in zip(self.variables, intervals):
            memory.write(index, value)
            note(index, value)
        steps = []
        for op in self.program.ops:
            shape = self.program.tensors[op.output].shape
            if op.code == Op.COPY:
                low, high = note(op.inputs[0], memory.read(op.inputs[0]))
                memory.copy(op.inputs[0], op.output)
                result = (low.reshape(shape), high.reshape(shape))
            else:
                x = [note(i, memory.read(i)) for i in op.inputs]
                low, high = _operation(op, x)
                result = (low.reshape(shape), high.reshape(shape))
                memory.write(op.output, result)
            steps.append(note(op.output, result))
        for index in range(len(self.program.tensors)):
            if index not in seen:
                note(index, memory.read(index))
        return Bounds(tuple(steps), seen, tuple(memory.read(i) for i in self.program.outputs),
                      memory.read(class_tensor(self.program)))


def free_states(program: Program, state: str) -> tuple[int, ...]:
    """The state tensors whose numbers are part of the question. state: "fresh" or "any"."""
    from .batch import state_tensors

    if state == "fresh":
        return ()
    if state != "any":
        raise ValueError(f'state is "fresh" or "any", not {state!r}')
    if reads_unwritten_arena(program):
        raise ValueError('state="any" can\'t be proved: the program reads arena bytes before it writes them, '
                         "so it sees leftovers of earlier calls")
    return state_tensors(program)


def bounds(program: Program, box: Box, state: str = "fresh") -> Bounds:
    """The bounds of every tensor for every input in the box."""
    program = validate(program)
    lows, highs = box.resolve(program)
    states = free_states(program, state)
    for index in states:
        low, high = LIMITS[program.tensors[index].dtype]
        lows.append(np.full(program.tensors[index].shape, low))
        highs.append(np.full(program.tensors[index].shape, high))
    return Analyzer(program, (*program.inputs, *states)).run(list(zip(lows, highs)))


__all__ = ["Analyzer", "Bounds", "Interval", "bounds", "class_tensor", "free_states"]
