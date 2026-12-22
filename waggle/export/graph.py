"""The graph of a program: tensors, operations and the bytes of the weights (DESIGN.md, sections 4 to 6)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from enum import IntEnum
from pathlib import Path

import numpy as np

from .memory import plan_arena

RELU = 1
WIDE = 2
CAUSAL = 4


class DType(IntEnum):
    I8 = 0
    I16 = 1
    I24 = 2
    U8 = 3
    I4 = 4
    T2 = 5


class Kind(IntEnum):
    ARENA = 0
    WEIGHTS = 1
    STATE = 2


class Op(IntEnum):
    LINEAR = 1
    EMBED = 2
    EMBED_SUM = 3
    LUT = 4
    ADD = 5
    MUL = 6
    CONCAT = 7
    CONV2D = 8
    DWCONV2D = 9
    MAXPOOL2D = 10
    AVGPOOL2D = 11
    MATMUL = 12
    SOFTMAX = 13
    WSUM = 14
    ARGMAX = 15
    COPY = 16
    REQUANT = 17


# Bytes of one stored number. I4 and T2 are packed, several numbers to a byte.
ITEM_BYTES = {DType.I8: 1, DType.I16: 2, DType.I24: 3, DType.U8: 1, DType.I4: 1, DType.T2: 1}
PER_BYTE = {DType.I4: 2, DType.T2: 4}
# What may be stored. The packed types also decode one code more (-8, -2); the runtime takes it as it is.
LIMITS = {
    DType.I8: (-128, 127), DType.I16: (-32768, 32767), DType.I24: (-(1 << 23), (1 << 23) - 1),
    DType.U8: (0, 255), DType.I4: (-8, 7), DType.T2: (-2, 1),
}


@dataclass(frozen=True)
class Tensor:
    """One tensor. `offset` is counted from the start of its block (arena, weights or state)."""

    dtype: DType
    shape: tuple[int, ...]
    kind: Kind = Kind.ARENA
    offset: int = 0
    scale: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", tuple(int(d) for d in self.shape))

    @property
    def count(self) -> int:
        return int(np.prod(self.shape, dtype=object))

    @property
    def nbytes(self) -> int:
        """Bytes in memory. A packed tensor starts each row (all behind the first index) on a new byte."""
        per = PER_BYTE.get(self.dtype)
        if per is None:
            return self.count * ITEM_BYTES[self.dtype]
        rows = self.shape[0] if len(self.shape) > 1 else 1
        return rows * ((self.count // rows + per - 1) // per)


@dataclass(frozen=True)
class Operation:
    """One operation. `inputs` and `output` are tensor numbers; a missing bias is simply left out."""

    code: Op
    inputs: tuple[int, ...]
    output: int
    flags: int = 0
    shift: int = 0
    mult: int = 0
    params: tuple[int, ...] = (0, 0, 0, 0)

    def __post_init__(self) -> None:
        object.__setattr__(self, "inputs", tuple(self.inputs))
        padded = tuple(self.params) + (0,) * max(0, 4 - len(self.params))
        object.__setattr__(self, "params", padded)


@dataclass(frozen=True)
class LearnRecord:
    """One trainable LINEAR (DESIGN.md, section 11): the operation, the exp table of the last one
    (0xFFFF for the others) and the integer steps."""

    op: int
    table: int = 0xFFFF
    w_mult: int = 1
    w_shift: int = 1
    b_mult: int = 1
    b_shift: int = 1
    back_mult: int = 0
    back_shift: int = 0
    reserved: int = 0


@dataclass(frozen=True)
class Program:
    tensors: tuple[Tensor, ...]
    ops: tuple[Operation, ...]
    inputs: tuple[int, ...]
    outputs: tuple[int, ...]
    weights: bytes = b""
    arena_size: int = 0
    state_size: int = 0
    learn: tuple[LearnRecord, ...] = ()

    def to_bytes(self) -> bytes:
        """The .wgl file. Checks the program first, so a broken one is never written."""
        from .fileformat import to_bytes

        return to_bytes(self)

    def save(self, path: str | Path) -> None:
        Path(path).write_bytes(self.to_bytes())

    def save_8xv(self, path: str | Path, name: str) -> None:
        """The .wgl as a TI-84 Plus CE AppVar called `name`, archived, ready to send to the calculator."""
        from .ti import save_8xv

        save_8xv(self, path, name)


def _row_length(shape: tuple[int, ...], size: int) -> int:
    return size // shape[0] if len(shape) > 1 else size


def pack(values: np.ndarray, dtype: DType) -> bytes:
    """Whole numbers to the bytes of the file, low byte and first element first."""
    array = np.asarray(values)
    if array.dtype.kind == "f" and not np.array_equal(array, np.rint(array)):
        raise ValueError(f"{dtype.name} stores whole numbers, got fractions")
    numbers = array.astype(np.int64)
    low, high = LIMITS[dtype]
    if numbers.size and (numbers.min() < low or numbers.max() > high):
        raise ValueError(f"values outside of {dtype.name} ({low} to {high})")
    per = PER_BYTE.get(dtype)
    if per is None:
        parts = [(numbers.ravel() >> (8 * i)) & 255 for i in range(ITEM_BYTES[dtype])]
        return np.stack(parts, axis=1).astype(np.uint8).tobytes()
    bits = 8 // per
    rows = numbers.reshape(-1, _row_length(numbers.shape, numbers.size))
    padded = np.zeros((rows.shape[0], (rows.shape[1] + per - 1) // per * per), dtype=np.int64)
    padded[:, :rows.shape[1]] = rows & ((1 << bits) - 1)
    groups = padded.reshape(rows.shape[0], -1, per)
    return (groups << (bits * np.arange(per))).sum(axis=2).astype(np.uint8).tobytes()


def unpack(data: bytes, dtype: DType, shape: tuple[int, ...]) -> np.ndarray:
    """The reverse of `pack`: an int64 array of the given shape."""
    raw = np.frombuffer(data, dtype=np.uint8).astype(np.int64)
    count = int(np.prod(shape))
    per = PER_BYTE.get(dtype)
    if per is None:
        width = ITEM_BYTES[dtype]
        numbers = (raw.reshape(count, width) << (8 * np.arange(width))).sum(axis=1)
        bits = 8 * width
    else:
        bits = 8 // per
        row = _row_length(shape, count)
        rows = raw.reshape(count // row, -1)
        split = (rows[:, :, None] >> (bits * np.arange(per))) & ((1 << bits) - 1)
        numbers = split.reshape(rows.shape[0], -1)[:, :row].ravel()
    if dtype != DType.U8:
        numbers = np.where(numbers >= 1 << (bits - 1), numbers - (1 << bits), numbers)
    return numbers.reshape(shape)


def assemble(
    tensors: Sequence[Tensor],
    ops: Sequence[Operation],
    inputs: Sequence[int],
    outputs: Sequence[int],
    values: Mapping[int, np.ndarray] | None = None,
    aliases: Mapping[int, int] | None = None,
    learn: Sequence[LearnRecord] = (),
) -> Program:
    """Builds a Program by hand: packs the weights and gives every tensor its place.

    `values` holds the numbers of each weight tensor. `aliases[i] = j` puts tensor i at the place of
    tensor j (a reshape, or an operation that works in place); i may not be larger than j. Offsets given
    in `tensors` are ignored.
    """
    values, aliases = dict(values or {}), dict(aliases or {})
    offsets: dict[int, int] = {}
    weights, state_size = bytearray(), 0
    for i, t in enumerate(tensors):
        if i in aliases or t.kind == Kind.ARENA:
            continue
        if t.kind == Kind.STATE:
            offsets[i], state_size = state_size, state_size + t.nbytes
            continue
        if i not in values:
            raise ValueError(f"weight tensor {i} has no values")
        array = np.asarray(values[i])
        if array.size != t.count:
            raise ValueError(f"weight tensor {i} needs {t.count} values, got {array.size}")
        offsets[i] = len(weights)
        weights += pack(array.reshape(t.shape), t.dtype)
    # Learning reads the inputs and outputs of the trainable operations after the run: they live to the end.
    kept = [i for r in learn for i in (ops[r.op].inputs[0], ops[r.op].output)]
    arena_offsets, arena_size = plan_arena(tensors, ops, inputs, [*outputs, *kept], aliases)
    offsets.update(arena_offsets)
    for i in aliases:
        root = aliases[i]
        while root in aliases:
            root = aliases[root]
        if tensors[i].kind != tensors[root].kind or tensors[i].nbytes > tensors[root].nbytes:
            raise ValueError(f"tensor {i} can't share the place of tensor {root}: other kind or too large")
        offsets[i] = offsets[root]
    placed = tuple(replace(t, offset=offsets[i]) for i, t in enumerate(tensors))
    return Program(placed, tuple(ops), tuple(inputs), tuple(outputs), bytes(weights), arena_size, state_size,
                   tuple(learn))
