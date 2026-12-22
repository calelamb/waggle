"""One-operation programs of random shapes, for measuring (waggle probe and targets/ti84ce/measure.py)."""

from __future__ import annotations

import numpy as np

from ..export.graph import CAUSAL, LIMITS, DType, Kind, Op, Operation, Program, Tensor, assemble, pack

I8, I16, I24, U8, I4, T2 = DType.I8, DType.I16, DType.I24, DType.U8, DType.I4, DType.T2
KINDS = [(op, d) for op in (Op.LINEAR, Op.CONV2D, Op.DWCONV2D) for d in ("I8", "I4", "T2")] + [
    (op, "I8") for op in (Op.EMBED, Op.EMBED_SUM, Op.LUT, Op.ADD, Op.MUL, Op.CONCAT, Op.MAXPOOL2D, Op.AVGPOOL2D,
                          Op.MATMUL, Op.SOFTMAX, Op.WSUM, Op.ARGMAX, Op.COPY, Op.REQUANT)] + [
    (Op.ARGMAX, "I16"), (Op.REQUANT, "I16")]


class _Builder:
    def __init__(self, rng: np.random.Generator) -> None:
        self.rng, self.tensors, self.values, self.inputs, self.data = rng, [], {}, [], []

    def size(self, low: int, high: int) -> int:
        """Between low and high, small numbers as likely per factor as large ones."""
        return int(np.floor(np.exp(self.rng.uniform(np.log(low), np.log(high + 1)))))

    def numbers(self, dtype: DType, shape: tuple, high: int | None = None) -> np.ndarray:
        low, top = (0, high - 1) if high else LIMITS[dtype]
        return self.rng.integers(low, top + 1, size=shape)

    def add(self, dtype: DType, shape: tuple, kind: Kind = Kind.ARENA) -> int:
        self.tensors.append(Tensor(dtype, shape, kind))
        return len(self.tensors) - 1

    def weight(self, dtype: DType, shape: tuple, values: np.ndarray | None = None) -> int:
        index = self.add(dtype, shape, Kind.WEIGHTS)
        self.values[index] = self.numbers(dtype, shape) if values is None else values
        return index

    def input(self, dtype: DType, shape: tuple, high: int | None = None) -> int:
        index = self.add(dtype, shape)
        self.inputs.append(index)
        self.data.append(pack(self.numbers(dtype, shape, high), dtype))
        return index

    def bias(self, outputs: int) -> int:
        return self.weight(I24, (outputs,), self.rng.integers(-2000, 2001, size=outputs))

    def settings(self) -> dict:
        """Multiplier and shift as the exporter would pick them (the shift loop costs a little per bit)."""
        return {"mult": int(self.rng.integers(64, 256)), "shift": int(self.rng.integers(7, 14))}

    def program(self, code: Op, inputs: list, dtype: DType, shape: tuple, **settings) -> tuple[Program, bytes]:
        out = self.add(dtype, shape)
        op = Operation(code, tuple(inputs), out, **settings)
        program = assemble(self.tensors, [op], self.inputs, [out], self.values)
        return program, b"".join(self.data)


def _linear(b: _Builder, wtype: DType):
    n, out = b.size(1, 256), b.size(1, 64)
    rows = (b.size(2, 8),) if b.rng.random() < 0.25 else ()
    inputs = [b.input(I8, rows + (n,)), b.weight(wtype, (out, n)), b.bias(out)]
    return b.program(Op.LINEAR, inputs, I8, rows + (out,), **b.settings())


def _conv(b: _Builder, wtype: DType, code: Op):
    h, w, c = b.size(3, 20), b.size(3, 20), b.size(1, 8)
    out = c if code == Op.DWCONV2D else b.size(1, 8)
    stride, pad = b.size(1, 2), int(b.rng.integers(0, 2))
    k = min(b.size(1, 5), h, w)
    weights = (c, k, k) if code == Op.DWCONV2D else (out, k, k, c)
    inputs = [b.input(I8, (h, w, c)), b.weight(wtype, weights), b.bias(out)]
    shape = ((h + 2 * pad - k) // stride + 1, (w + 2 * pad - k) // stride + 1, out)
    return b.program(code, inputs, I8, shape, params=(stride, pad), **b.settings())


def _pool(b: _Builder, code: Op):
    h, w, c = b.size(2, 24), b.size(2, 24), b.size(1, 16)
    size = min(b.size(1, 5), h, w)
    stride = b.size(1, 3)
    shape = ((h - size) // stride + 1, (w - size) // stride + 1, c)
    settings = b.settings() if code == Op.AVGPOOL2D else {}
    return b.program(code, [b.input(I8, (h, w, c))], I8, shape, params=(size, stride), **settings)


def _embed(b: _Builder, code: Op):
    d, t, rows = b.size(1, 64), b.size(1, 64), b.size(1, 256)
    inputs = [b.input(U8, (t,), high=rows), b.weight(I8, (rows, d))]
    if code == Op.EMBED:
        return b.program(code, inputs, I8, (t, d))
    return b.program(code, inputs, I8, (d,), **b.settings())


def _elementwise(b: _Builder, code: Op, dtype: DType):
    n = b.size(1, 4096)
    if code == Op.LUT:
        return b.program(code, [b.input(I8, (n,)), b.weight(I8, (256,))], I8, (n,))
    if code == Op.COPY:
        return b.program(code, [b.input(I8, (n,))], I8, (n,))
    if code == Op.REQUANT:
        return b.program(code, [b.input(dtype, (n,))], I8, (n,), **b.settings())
    inputs = [b.input(I8, (n,)), b.input(I8, (n,))]
    extra = {"params": (int(b.rng.integers(1, 256)),)} if code == Op.ADD else {}
    return b.program(code, inputs, I8, (n,), **b.settings(), **extra)


def _concat(b: _Builder):
    rows = b.size(1, 32)
    widths = [b.size(1, 64) for _ in range(int(b.rng.integers(2, 5)))]
    inputs = [b.input(I8, (rows, n)) for n in widths]
    return b.program(Op.CONCAT, inputs, I8, (rows, sum(widths)))


def _matmul(b: _Builder, code: Op):
    m, n, k = b.size(1, 24), b.size(1, 24), b.size(1, 64)
    if code == Op.MATMUL:
        inputs = [b.input(I8, (m, k)), b.input(I8, (n, k))]
        return b.program(code, inputs, I8, (m, n), **b.settings())
    inputs = [b.input(I8, (m, n)), b.input(I8, (n, k))]
    return b.program(code, inputs, I8, (m, k), **b.settings())


def _softmax(b: _Builder):
    causal = b.rng.random() < 0.5
    shape = (b.size(2, 24), b.size(2, 64)) if causal or b.rng.random() < 0.5 else (b.size(2, 256),)
    curve = np.rint(255 * np.exp(-np.arange(256) / 8)).astype(int)
    inputs = [b.input(I8, shape), b.weight(U8, (256,), curve)]
    return b.program(Op.SOFTMAX, inputs, I8, shape, flags=CAUSAL if causal else 0)


def _argmax(b: _Builder, dtype: DType):
    shape = (b.size(2, 32), b.size(2, 128)) if b.rng.random() < 0.5 else (b.size(2, 256),)
    return b.program(Op.ARGMAX, [b.input(dtype, shape)], U8, (shape[0] if len(shape) == 2 else 1,))


def sample(code: Op, dtype: str, rng: np.random.Generator) -> tuple[Program, bytes]:
    """A program with one operation of a random shape, and the joined bytes of its inputs."""
    b, d = _Builder(rng), DType[dtype]
    if code == Op.LINEAR:
        return _linear(b, d)
    if code in (Op.CONV2D, Op.DWCONV2D):
        return _conv(b, d, code)
    if code in (Op.MAXPOOL2D, Op.AVGPOOL2D):
        return _pool(b, code)
    if code in (Op.EMBED, Op.EMBED_SUM):
        return _embed(b, code)
    if code in (Op.MATMUL, Op.WSUM):
        return _matmul(b, code)
    if code == Op.CONCAT:
        return _concat(b)
    if code == Op.SOFTMAX:
        return _softmax(b)
    if code == Op.ARGMAX:
        return _argmax(b, d)
    return _elementwise(b, code, d)


def chain() -> tuple[Program, bytes]:
    """Eight small operations in a row, to see what wgl_run costs beside them."""
    b = _Builder(np.random.default_rng(1))
    x = b.input(I8, (8,))
    ops = []
    for _ in range(8):
        out = b.add(I8, (8,))
        ops.append(Operation(Op.COPY, (x,), out))
        x = out
    return assemble(b.tensors, ops, b.inputs, [x], b.values), b"".join(b.data)
