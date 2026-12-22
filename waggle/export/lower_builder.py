"""The graph while it is being written: tensors, operations with their real factors, and weights."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from .checks import REQUANT_OPS, FormatError, validate
from .graph import RELU, DType, Kind, Op, Operation, Program, Tensor, assemble
from .lower_learn import Learn, Trained, learn_records
from .lower_scale import ExportError, multipliers


@dataclass(frozen=True)
class Value:
    """A tensor of the program as the lowering sees it. Real value = scale times stored number.

    deferred: the scale is not decided, a ReLU that follows decides it.
    """

    tensor: int
    shape: tuple[int, ...]
    scale: float = 1.0
    dtype: DType = DType.I8
    kind: Kind = Kind.ARENA
    deferred: bool = False


@dataclass(frozen=True)
class Record:
    """An operation whose mult and shift are still real factors."""

    code: Op
    inputs: tuple[int, ...]
    output: int
    where: str
    ratios: tuple[float, ...] = ()
    flags: int = 0
    params: tuple[int, ...] = ()
    learn: Trained | None = None    # a LINEAR that goes on learning


class GraphWriter:
    """Collects a program. The lists only grow; finish() tidies up and assembles."""

    def __init__(self) -> None:
        self.tensors: list[Tensor] = []
        self.records: list[Record] = []
        self.values: dict[int, np.ndarray] = {}
        self.aliases: dict[int, int] = {}
        self.inputs: list[int] = []
        self.deferred: set[int] = set()

    def tensor(self, dtype: DType, shape: Sequence[int], kind: Kind = Kind.ARENA, scale: float = 1.0) -> int:
        shape = tuple(int(d) for d in shape)
        if not 1 <= len(shape) <= 4 or not all(1 <= d <= 0xFFFF for d in shape):
            raise ExportError(f"the shape {shape} is not 1 to 4 sides of 1 to 65535")
        self.tensors.append(Tensor(dtype, shape, kind, 0, float(scale)))
        return len(self.tensors) - 1

    def constant(self, dtype: DType, values: np.ndarray, scale: float = 1.0) -> int:
        index = self.tensor(dtype, values.shape, Kind.WEIGHTS, scale)
        self.values[index] = values
        return index

    def input(self, dtype: DType, shape: Sequence[int], scale: float) -> Value:
        index = self.tensor(dtype, shape, Kind.ARENA, scale)
        self.inputs.append(index)
        return Value(index, tuple(shape), scale, dtype)

    def emit(
        self, code: Op, inputs: Sequence[Value | int], shape: Sequence[int], where: str, scale: float | None = 1.0,
        ratios: Sequence[float] = (), dtype: DType = DType.I8, flags: int = 0, params: Sequence[int] = (),
        into: Value | None = None,
    ) -> Value:
        """One operation. `ratios` are the factors from the sum to the result, for a scale of 1.

        With ratios, give the factors as sum scales: they are divided by the output scale here.
        """
        deferred = scale is None
        scale = 1.0 if deferred else float(scale)
        factors = [r / scale for r in ratios]
        if factors and max(factors) > 127:  # a coarser result is safe: nothing gets cut off
            scale *= max(factors) / 127
            factors = [r / scale for r in ratios]
        output = into.tensor if into else self.tensor(dtype, shape, Kind.ARENA, scale)
        indices = tuple(x.tensor if isinstance(x, Value) else x for x in inputs)
        self.records.append(Record(code, indices, output, where, tuple(factors), flags, tuple(params)))
        if deferred:
            self.deferred.add(output)
        kind = into.kind if into else Kind.ARENA
        return Value(output, tuple(int(d) for d in shape), scale, dtype, kind, deferred)

    def reshape(self, value: Value, shape: Sequence[int]) -> Value:
        """The same bytes with another shape. Costs nothing."""
        shape = tuple(int(d) for d in shape)
        if shape == value.shape:
            return value
        if int(np.prod(shape)) != int(np.prod(value.shape)):
            raise ExportError(f"the shape {value.shape} can't become {shape}")
        index = self.tensor(value.dtype, shape, value.kind, value.scale)
        self.aliases[index] = value.tensor
        return replace(value, tensor=index, shape=shape)

    def mark_trainable(self, info: Trained) -> None:
        """The operation just written goes on learning on the device."""
        self.records[-1] = replace(self.records[-1], learn=info)

    # ---- finishing ----

    def _uses(self, outputs: Sequence[int]) -> dict[int, int]:
        count: dict[int, int] = {}
        for index in [i for r in self.records for i in r.inputs] + list(outputs) + list(self.aliases.values()):
            count[index] = count.get(index, 0) + 1
        return count

    def _fuse_relu(self, outputs: Sequence[int]) -> list[Record]:
        """A REQUANT with RELU becomes part of the operation that made its input, if nobody else reads that."""
        uses = self._uses(outputs)
        records: list[Record] = []
        for record in self.records:
            source = record.inputs[0]
            last = records[-1] if records else None
            fits = record.code == Op.REQUANT and record.flags == RELU and last is not None
            if fits and last.output == source and uses.get(source) == 1 and last.code in REQUANT_OPS \
                    and last.flags == 0 and self.tensors[source].kind == Kind.ARENA:
                factors = tuple(r * record.ratios[0] for r in last.ratios)
                records[-1] = replace(last, output=record.output, ratios=factors, flags=RELU)
            else:
                records.append(record)
        return records

    def _operation(self, record: Record, renumber: dict[int, int]) -> Operation:
        inputs = tuple(renumber[i] for i in record.inputs)
        params = record.params
        shift, mult = 0, 0
        if record.code == Op.ADD:
            factors, order = record.ratios, (0, 1)
            if factors[1] > factors[0]:  # mult may not be 0, so the larger factor goes first
                factors, order = factors[::-1], (1, 0)
            shift, (mult, other) = multipliers(factors, record.where)
            inputs, params = tuple(inputs[i] for i in order), (other,)
        elif record.code in REQUANT_OPS:
            shift, (mult,) = multipliers(record.ratios, record.where)
        return Operation(record.code, inputs, renumber[record.output], record.flags, shift, mult, params)

    def finish(self, outputs: Sequence[Value], learn: Learn | None = None) -> Program:
        """Fuse, drop what nothing uses, pick mult and shift, plan the memory and check the program."""
        wanted = [v.tensor for v in outputs]
        records = self._fuse_relu(wanted)
        learned = learn_records(self, records, wanted, learn)
        used = set(self.inputs) | set(wanted)
        used |= {i for r in records for i in (*r.inputs, r.output)}
        used |= {r.table for r in learned if r.table != 0xFFFF}
        for index in list(used):
            while index in self.aliases:
                index = self.aliases[index]
                used.add(index)
        left = sorted(used & self.deferred)
        if left:
            raise ExportError("a layer before a ReLU passes its result to something else as well; "
                              "give that layer its own observer by not sharing it between Sequentials")
        renumber = {old: new for new, old in enumerate(sorted(used))}
        learned = [replace(r, table=renumber.get(r.table, r.table)) for r in learned]
        program = assemble(
            [self.tensors[i] for i in sorted(used)],
            [self._operation(r, renumber) for r in records],
            [renumber[i] for i in self.inputs],
            [renumber[i] for i in wanted],
            {renumber[i]: v for i, v in self.values.items() if i in used},
            {renumber[i]: renumber[j] for i, j in self.aliases.items() if i in used},
            learned,
        )
        try:  # the exporter proves as it goes; this is the second wall
            return validate(program)
        except FormatError as error:
            raise ExportError(f"the runtime would refuse this program: {error}") from error


__all__ = ["GraphWriter", "Record", "Value"]
