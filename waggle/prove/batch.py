"""Many runs of a program at once, with the interpreter's integer arithmetic and memory layout.

>>> answers = evaluate(program, inputs)          # inputs [N, *shape]; the result has N rows

Row n is what `Interpreter(program).run(...)` gives for row n from a fresh start. Each run has its own
arena and state, so tensors that share bytes behave as on the device.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from waggle.export.checks import validate
from waggle.export.graph import ITEM_BYTES, PER_BYTE, DType, Kind, Op, Operation, Program, Tensor
from waggle.interp import NUMPY_TYPES, quantize_input

from .kernels import KERNELS
from .memory import layout

CHUNK = 8192    # runs in memory at one time


def state_tensors(program: Program) -> tuple[int, ...]:
    """One tensor number for each separate piece of state, in order. Views of the same numbers count once."""
    found: dict[tuple, int] = {}
    for index, t in enumerate(program.tensors):
        if t.kind == Kind.STATE:
            found.setdefault((t.offset, t.nbytes, layout(t)), index)
    end = 0
    for offset, nbytes, _ in sorted(found, key=lambda key: key[:2]):
        if offset < end:
            raise ValueError("state tensors overlap in part, so their numbers can't be chosen one by one")
        end = offset + nbytes
    return tuple(found.values())


def pack_rows(values: np.ndarray, t: Tensor) -> np.ndarray:
    """[B, *shape] whole numbers to [B, bytes], laid out as in the file."""
    runs = len(values)
    numbers = values.astype(np.int64).reshape(runs, t.count)
    per = PER_BYTE.get(t.dtype)
    if per is None:
        width = ITEM_BYTES[t.dtype]
        parts = (numbers[:, :, None] >> (8 * np.arange(width))) & 255
        return parts.reshape(runs, t.count * width).astype(np.uint8)
    length = t.count // t.shape[0] if len(t.shape) > 1 else t.count
    rows = numbers.reshape(-1, length)
    padded = np.zeros((len(rows), (length + per - 1) // per * per), dtype=np.int64)
    padded[:, :length] = rows & ((1 << (8 // per)) - 1)
    groups = padded.reshape(len(rows), -1, per)
    return (groups << (8 // per * np.arange(per))).sum(axis=2).astype(np.uint8).reshape(runs, t.nbytes)


def unpack_rows(raw: np.ndarray, t: Tensor) -> np.ndarray:
    """The reverse of pack_rows, as int64."""
    runs = len(raw)
    if t.dtype == DType.I8:
        return raw.view(np.int8).astype(np.int64).reshape(runs, *t.shape)
    per = PER_BYTE.get(t.dtype)
    if per is None:
        width = ITEM_BYTES[t.dtype]
        bits = 8 * width
        parts = raw.astype(np.int64).reshape(runs, t.count, width)
        numbers = (parts << (8 * np.arange(width))).sum(axis=2)
    else:
        bits = 8 // per
        length = t.count // t.shape[0] if len(t.shape) > 1 else t.count
        rows = raw.astype(np.int64).reshape(runs * (t.count // length), -1)
        split = (rows[:, :, None] >> (bits * np.arange(per))) & ((1 << bits) - 1)
        numbers = split.reshape(len(rows), -1)[:, :length].reshape(runs, t.count)
    if t.dtype != DType.U8:
        numbers = np.where(numbers >= 1 << (bits - 1), numbers - (1 << bits), numbers)
    return numbers.reshape(runs, *t.shape)


class Memory:
    """The arenas and states of `runs` runs, and the one block of weights."""

    def __init__(self, program: Program, runs: int) -> None:
        self.program = program
        self.blocks = {Kind.ARENA: np.zeros((runs, program.arena_size), dtype=np.uint8),
                       Kind.STATE: np.zeros((runs, program.state_size), dtype=np.uint8),
                       Kind.WEIGHTS: np.frombuffer(program.weights, dtype=np.uint8)[None]}

    def region(self, index: int) -> np.ndarray:
        t = self.program.tensors[index]
        return self.blocks[t.kind][:, t.offset:t.offset + t.nbytes]

    def read(self, index: int) -> np.ndarray:
        """A new array [B, *shape]."""
        return unpack_rows(self.region(index).copy(), self.program.tensors[index])

    def write(self, index: int, values: np.ndarray) -> None:
        self.region(index)[:] = pack_rows(values, self.program.tensors[index])

    def execute(self, op: Operation) -> None:
        if op.code == Op.COPY:
            self.region(op.output)[:] = self.region(op.inputs[0]).copy()
            return
        x = [self.read(i) for i in op.inputs]
        out = self.program.tensors[op.output]
        values = KERNELS[op.code](op, x)
        self.write(op.output, values.reshape(len(values), *out.shape))


def _columns(program: Program, indices: Sequence[int], given: Sequence, what: str) -> list[np.ndarray]:
    """One array [N, *shape] of stored numbers for each tensor."""
    if len(given) != len(indices):
        raise ValueError(f"the program has {len(indices)} {what}, got {len(given)}")
    columns = []
    for index, value in zip(indices, given):
        t = program.tensors[index]
        numbers = quantize_input(value, t.dtype, t.scale)
        if numbers.ndim == 0 or len(numbers) == 0 or numbers.size != len(numbers) * t.count:
            raise ValueError(f"{what} need the shape [N, {', '.join(map(str, t.shape))}], got {numbers.shape}")
        columns.append(numbers.reshape(len(numbers), *t.shape))
    if len({len(c) for c in columns}) > 1:
        raise ValueError(f"the {what} hold different numbers of runs")
    return columns


def run_batch(program: Program, inputs: list[np.ndarray], states: list[np.ndarray], wanted: Sequence[int],
              runs: int) -> list[np.ndarray]:
    """One pass over all operations for stored numbers that were already checked. Returns `wanted`."""
    memory = Memory(program, runs)
    for index, values in zip(state_tensors(program) if states else (), states):
        memory.write(index, values)
    for index, values in zip(program.inputs, inputs):
        memory.write(index, values)
    for op in program.ops:
        memory.execute(op)
    return [memory.read(i).astype(NUMPY_TYPES[program.tensors[i].dtype]) for i in wanted]


def evaluate(program: Program, batch: object, state: object = None):
    """The outputs for every row of `batch`: one array [N, *shape] for each input (or the array itself
    for a program with one input). `state` is None or "fresh" for zeros, or one array [N, *shape] for
    each tensor of state_tensors(program). Returns like Interpreter.run, with N in front."""
    program = validate(program)
    given = batch if isinstance(batch, (list, tuple)) else [batch]
    inputs = _columns(program, program.inputs, given, "inputs")
    if not inputs:
        raise ValueError("a program without inputs has nothing to run over")
    runs = len(inputs[0])
    states: list[np.ndarray] = []
    if state is not None and not (isinstance(state, str) and state == "fresh"):
        states = _columns(program, state_tensors(program), state, "states")
        if states and len(states[0]) != runs:
            raise ValueError("the states hold another number of runs than the inputs")
    parts = [run_batch(program, [c[at:at + CHUNK] for c in inputs], [c[at:at + CHUNK] for c in states],
                       program.outputs, min(CHUNK, runs - at)) for at in range(0, runs, CHUNK)]
    results = tuple(np.concatenate(column) for column in zip(*parts))
    return results[0] if len(results) == 1 else results
