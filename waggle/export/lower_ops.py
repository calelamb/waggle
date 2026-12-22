"""What a model's own `export_steps` can say, and what the layers are made of."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace

import numpy as np

from .graph import RELU, DType, Op
from .lower_builder import GraphWriter, Value
from .lower_scale import ExportError


class MathOps:
    """Math on values. Every scale may be given; without one a scale is taken that never cuts off."""

    writer: GraphWriter

    def requant(self, v: Value, scale: float, where: str = "requant", flags: int = 0) -> Value:
        """The same values on another scale."""
        source = self.writer.aliases.get(v.tensor)
        if v.deferred and source is not None:  # work on the rows the layer wrote, then take the shape again
            del self.writer.aliases[v.tensor]
            flat = replace(v, tensor=source, shape=self.writer.tensors[source].shape)
            return self.reshape(self.requant(flat, scale, where, flags), v.shape)
        if not flags and abs(scale - v.scale) <= 1e-9 * scale:
            return v
        return self.writer.emit(Op.REQUANT, [v], v.shape, where, scale, [v.scale], flags=flags)

    def relu(self, v: Value, scale: float | None = None, where: str = "relu") -> Value:
        return self.requant(v, v.scale if scale is None else scale, where, RELU)

    def add(self, a: Value, b: Value, scale: float | None = None, where: str = "add",
            into: Value | None = None) -> Value:
        self._same_shape(a, b, where)
        scale = a.scale + b.scale if scale is None else scale
        return self.writer.emit(Op.ADD, [a, b], a.shape, where, scale, [a.scale, b.scale], into=into)

    def mul(self, a: Value, b: Value, scale: float | None = None, where: str = "mul") -> Value:
        self._same_shape(a, b, where)
        scale = a.scale * b.scale * 127 if scale is None else scale
        return self.writer.emit(Op.MUL, [a, b], a.shape, where, scale, [a.scale * b.scale])

    def concat(self, values: Sequence[Value], scale: float | None = None, where: str = "concat") -> Value:
        """Side by side along the last index; inputs on other scales are converted first."""
        if len(values) < 2 or any(v.shape[:-1] != values[0].shape[:-1] for v in values):
            raise ExportError(f"{where}: concat needs two or more values that differ only in the last side")
        scale = max(v.scale for v in values) if scale is None else scale
        parts = [self.requant(v, scale, where) for v in values]
        while len(parts) > 1:  # CONCAT takes at most four
            group, parts = parts[:4], parts[4:]
            shape = (*group[0].shape[:-1], sum(v.shape[-1] for v in group))
            joined = self.writer.emit(Op.CONCAT, group, shape, where, scale, bound=max(v.bound for v in group))
            parts.insert(0, joined)
        return parts[0]

    def apply(self, function: Callable[[np.ndarray], np.ndarray], v: Value, scale: float,
              where: str = "apply", into: Value | None = None) -> Value:
        """Any function of one number, as a table of 256."""
        if v.dtype != DType.I8 or v.deferred:
            raise ExportError(f"{where}: a table needs an int8 value")
        inside = np.maximum(np.arange(-128, 128), -127) * v.scale
        table = np.clip(np.rint(np.asarray(function(inside), dtype=np.float64) / scale), -127, 127)
        index = self.writer.constant(DType.I8, table.astype(np.int64), scale)
        bound = int(np.abs(table).max())
        return self.writer.emit(Op.LUT, [v, index], v.shape, where, scale, bound=bound, into=into)

    def tanh(self, v: Value, where: str = "tanh", into: Value | None = None) -> Value:
        return self.apply(np.tanh, v, 1 / 127, where, into)

    def sigmoid(self, v: Value, where: str = "sigmoid") -> Value:
        return self.apply(lambda x: 1 / (1 + np.exp(-x)), v, 1 / 127, where)

    def reshape(self, v: Value, shape: Sequence[int]) -> Value:
        return self.writer.reshape(v, shape)

    def rows(self, v: Value) -> Value:
        """Three and four sides become [rows, last side], which LINEAR can read."""
        if len(v.shape) <= 2:
            return v
        return self.writer.reshape(v, (int(np.prod(v.shape[:-1])), v.shape[-1]))

    def argmax(self, v: Value, where: str = "argmax") -> Value:
        if len(v.shape) > 2 or v.shape[-1] > 256:
            raise ExportError(f"{where}: ARGMAX reads [n] or [m, n] with n up to 256, not {v.shape}")
        shape = (v.shape[0] if len(v.shape) == 2 else 1,)
        out = self.writer.emit(Op.ARGMAX, [v], shape, where, 1.0, dtype=DType.U8, bound=255)
        return replace(out, scale=1.0)

    def _same_shape(self, a: Value, b: Value, where: str) -> None:
        if a.shape != b.shape:
            raise ExportError(f"{where}: shapes {a.shape} and {b.shape} differ, the runtime does not broadcast")
