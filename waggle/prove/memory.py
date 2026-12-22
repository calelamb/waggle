"""The arena and state while bounds are computed.

Bytes that are known for certain are kept as bytes, so tensors that share a place, views and copies
behave as on the device. A tensor that can hold several values is kept as its two arrays. Reading bytes
in another way than they were written gives the whole range of the type, which is always sound.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from waggle.export.graph import LIMITS, PER_BYTE, Kind, Program, Tensor, pack, unpack
from waggle.export.graph import _row_length as row_length

Interval = tuple[np.ndarray, np.ndarray]


def layout(t: Tensor) -> tuple:
    """What fixes which bytes hold which number. A packed type starts every row (all behind the first index)
    on a new byte, so there the row length matters too: T2 [2, 3] and T2 [6] are both 2 bytes of 6 numbers,
    and so are T2 [3, 2, 3] and T2 [6, 3] with 18, each pair laid out differently."""
    return (t.dtype, t.count, row_length(t.shape, t.count) if t.dtype in PER_BYTE else None)


class IntervalMemory:
    """One run over boxes. After wgl_start the arena and state are zeros, so every byte starts known."""

    def __init__(self, program: Program, constants: Mapping[int, Interval]) -> None:
        self.program = program
        self.constants = constants
        sizes = {Kind.ARENA: program.arena_size, Kind.STATE: program.state_size}
        self.bytes = {kind: bytearray(size) for kind, size in sizes.items()}
        self.known = {kind: np.ones(size, dtype=bool) for kind, size in sizes.items()}
        self.ranges: dict[tuple[Kind, int], tuple] = {}    # (block, offset) -> (end, layout, low, high)

    def read(self, index: int) -> Interval:
        if index in self.constants:
            return self.constants[index]
        t = self.program.tensors[index]
        start, end = t.offset, t.offset + t.nbytes
        if self.known[t.kind][start:end].all():
            values = unpack(bytes(self.bytes[t.kind][start:end]), t.dtype, t.shape)
            return values, values
        found = self.ranges.get((t.kind, start))
        if found is not None and found[:2] == (end, layout(t)):
            return found[2].reshape(t.shape), found[3].reshape(t.shape)
        low, high = LIMITS[t.dtype]
        return np.full(t.shape, low, dtype=np.int64), np.full(t.shape, high, dtype=np.int64)

    def write(self, index: int, value: Interval) -> None:
        t = self.program.tensors[index]
        start, end = t.offset, t.offset + t.nbytes
        low, high = (np.asarray(v, dtype=np.int64).reshape(t.shape) for v in value)
        for key in [k for k, v in self.ranges.items() if k[0] == t.kind and k[1] < end and start < v[0]]:
            del self.ranges[key]
        exact = np.array_equal(low, high)
        self.known[t.kind][start:end] = exact
        if exact:
            self.bytes[t.kind][start:end] = pack(low, t.dtype)
        else:
            self.ranges[(t.kind, start)] = (end, layout(t), low.ravel(), high.ravel())

    def copy(self, source: int, target: int) -> None:
        a, y = self.program.tensors[source], self.program.tensors[target]
        start, end = a.offset, a.offset + a.nbytes
        if a.kind != Kind.WEIGHTS and self.known[a.kind][start:end].all():
            data = bytes(self.bytes[a.kind][start:end])
        elif a.kind == Kind.WEIGHTS:
            data = self.program.weights[start:end]
        else:
            self.write(target, self.read(source))
            return
        self.write(target, (np.zeros(y.shape), np.zeros(y.shape)))    # forgets what lay there
        self.bytes[y.kind][y.offset:y.offset + y.nbytes] = data


def reads_unwritten_arena(program: Program) -> bool:
    """True if a run can see arena bytes that it did not write: leftovers of an earlier call."""
    written = np.zeros(program.arena_size, dtype=bool)

    def mark(index: int) -> None:
        t = program.tensors[index]
        if t.kind == Kind.ARENA:
            written[t.offset:t.offset + t.nbytes] = True

    def unwritten(index: int) -> bool:
        t = program.tensors[index]
        return t.kind == Kind.ARENA and not written[t.offset:t.offset + t.nbytes].all()

    for index in program.inputs:
        mark(index)
    for op in program.ops:
        if any(unwritten(i) for i in op.inputs):
            return True
        mark(op.output)
    return any(unwritten(i) for i in program.outputs)


__all__ = ["Interval", "IntervalMemory", "reads_unwritten_arena"]
