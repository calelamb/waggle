"""Every check a program has to pass before anything runs. runtime/check.c, range.c and learn_check.c do the
same in C."""

from __future__ import annotations

from enum import IntEnum

import numpy as np

from .graph import CAUSAL, PER_BYTE, RELU, WIDE, DType, Kind, Op, Operation, Program, Tensor, unpack

MAX_BYTES = 0xFFFFFF    # the eZ80 addresses 24 bits; also keeps every sum of offsets inside 32 bits
MAX_TERMS = 65535       # numbers in one sum, so that the sum fits 32 bits whatever the weights say
SUM_LIMIT = (1 << 22) - 1
ACTIVATION = 128        # the largest size of an I8 activation: a caller may write -128
REQUANT_OPS = frozenset({Op.LINEAR, Op.EMBED_SUM, Op.ADD, Op.MUL, Op.CONV2D, Op.DWCONV2D, Op.AVGPOOL2D,
                         Op.MATMUL, Op.WSUM, Op.REQUANT})
IN_PLACE_OPS = frozenset({Op.LUT, Op.REQUANT, Op.ADD, Op.MUL, Op.COPY})
INPUT_COUNTS = {
    Op.LINEAR: (2, 3), Op.EMBED: (2, 2), Op.EMBED_SUM: (2, 2), Op.LUT: (2, 2), Op.ADD: (2, 2), Op.MUL: (2, 2),
    Op.CONCAT: (2, 4), Op.CONV2D: (2, 3), Op.DWCONV2D: (2, 3), Op.MAXPOOL2D: (1, 1), Op.AVGPOOL2D: (1, 1),
    Op.MATMUL: (2, 2), Op.SOFTMAX: (2, 2), Op.WSUM: (2, 2), Op.ARGMAX: (1, 1), Op.COPY: (1, 1),
    Op.REQUANT: (1, 1),
}


class Reason(IntEnum):
    """The same numbers as the WGL_E_ codes of the C runtime."""

    OK = 0
    SIZE = 1
    MAGIC = 2
    CRC = 3
    HEADER = 4
    TENSOR = 5
    OPERATION = 6
    SHAPE = 7
    OVERLAP = 8
    IO = 9
    ID = 10       # these two are reasons of running and learning, not of the file
    START = 11
    RANGE = 12
    LEARN = 13


class FormatError(ValueError):
    def __init__(self, reason: Reason, message: str) -> None:
        super().__init__(f"{reason.name}: {message}")
        self.reason = reason


def _need(condition: bool, reason: Reason, message: str) -> None:
    if not condition:
        raise FormatError(reason, message)


def _is(t: Tensor, dtype: DType, *ndims: int) -> bool:
    return t.dtype == dtype and len(t.shape) in ndims


def _result(op: Operation) -> DType:
    return DType.I16 if op.flags & WIDE else DType.I8


def _out(y: Tensor, dtype: DType, shape: tuple[int, ...]) -> bool:
    return y.dtype == dtype and y.shape == shape


def _weights_ok(w: Tensor, ndim: int) -> bool:
    return w.dtype in (DType.I8, DType.I4, DType.T2) and len(w.shape) == ndim


def _bias_ok(x: list[Tensor], outputs: int) -> bool:
    return len(x) < 3 or _out(x[2], DType.I24, (outputs,))


def _window(size: int, kernel: int, stride: int, pad: int) -> int:
    """How many places a window has along one side; 0 if it doesn't fit at all."""
    room = size + 2 * pad - kernel
    return room // stride + 1 if room >= 0 else 0


def _shape_linear(op: Operation, x: list[Tensor], y: Tensor) -> bool:
    a, w = x[0], x[1]
    if not (_is(a, DType.I8, 1, 2) and _weights_ok(w, 2) and w.shape[1] == a.shape[-1]):
        return False
    return _bias_ok(x, w.shape[0]) and _out(y, _result(op), a.shape[:-1] + (w.shape[0],))


def _shape_embed(op: Operation, x: list[Tensor], y: Tensor) -> bool:
    ids, table = x
    if not (_is(ids, DType.U8, 1) and _is(table, DType.I8, 2)):
        return False
    if op.code == Op.EMBED:
        return _out(y, DType.I8, (ids.shape[0], table.shape[1]))
    return _out(y, _result(op), (table.shape[1],))


def _shape_elementwise(op: Operation, x: list[Tensor], y: Tensor) -> bool:
    a = x[0]
    if op.code == Op.LUT:
        return a.dtype == DType.I8 and _out(x[1], DType.I8, (256,)) and _out(y, DType.I8, a.shape)
    if op.code in (Op.ADD, Op.MUL):
        return a.dtype == DType.I8 and _out(x[1], DType.I8, a.shape) and _out(y, _result(op), a.shape)
    if op.code == Op.REQUANT:
        return a.dtype in (DType.I8, DType.I16) and _out(y, _result(op), a.shape)
    same_layout = a.dtype not in PER_BYTE or a.shape == y.shape
    return y.dtype == a.dtype and y.count == a.count and same_layout


def _shape_concat(op: Operation, x: list[Tensor], y: Tensor) -> bool:
    first = x[0].shape
    if any(t.dtype != DType.I8 or len(t.shape) != len(first) or t.shape[:-1] != first[:-1] for t in x):
        return False
    return _out(y, DType.I8, first[:-1] + (sum(t.shape[-1] for t in x),))


def _shape_conv(op: Operation, x: list[Tensor], y: Tensor) -> bool:
    a, w = x[0], x[1]
    depthwise = op.code == Op.DWCONV2D
    if not (_is(a, DType.I8, 3) and _weights_ok(w, 3 if depthwise else 4)):
        return False
    height, width, channels = a.shape
    kh, kw = w.shape[1], w.shape[2]
    if (w.shape[0] if depthwise else w.shape[3]) != channels:
        return False
    if kh * kw * (1 if depthwise else channels) > MAX_TERMS:
        return False
    stride, pad = op.params[0], op.params[1]
    size = (_window(height, kh, stride, pad), _window(width, kw, stride, pad), w.shape[0])
    return _bias_ok(x, w.shape[0]) and _out(y, _result(op), size)


def _shape_pool(op: Operation, x: list[Tensor], y: Tensor) -> bool:
    a = x[0]
    if not _is(a, DType.I8, 3):
        return False
    size, stride = op.params[0], op.params[1]
    if op.code == Op.AVGPOOL2D and size * size > MAX_TERMS:
        return False
    shape = (_window(a.shape[0], size, stride, 0), _window(a.shape[1], size, stride, 0), a.shape[2])
    return _out(y, DType.I8 if op.code == Op.MAXPOOL2D else _result(op), shape)


def _shape_products(op: Operation, x: list[Tensor], y: Tensor) -> bool:
    a, b = x
    if not (_is(a, DType.I8, 2) and _is(b, DType.I8, 2)):
        return False
    if op.code == Op.MATMUL:
        return a.shape[1] == b.shape[1] and _out(y, _result(op), (a.shape[0], b.shape[0]))
    return a.shape[1] == b.shape[0] and _out(y, _result(op), (a.shape[0], b.shape[1]))


def _shape_choice(op: Operation, x: list[Tensor], y: Tensor) -> bool:
    a = x[0]
    if op.code == Op.SOFTMAX:
        return _is(a, DType.I8, 1, 2) and _out(x[1], DType.U8, (256,)) and _out(y, DType.I8, a.shape)
    if a.dtype not in (DType.I8, DType.I16) or len(a.shape) > 2 or a.shape[-1] > 256:
        return False
    return _out(y, DType.U8, (a.shape[0] if len(a.shape) == 2 else 1,))


SHAPES = {
    Op.LINEAR: _shape_linear, Op.EMBED: _shape_embed, Op.EMBED_SUM: _shape_embed, Op.LUT: _shape_elementwise,
    Op.ADD: _shape_elementwise, Op.MUL: _shape_elementwise, Op.CONCAT: _shape_concat, Op.CONV2D: _shape_conv,
    Op.DWCONV2D: _shape_conv, Op.MAXPOOL2D: _shape_pool, Op.AVGPOOL2D: _shape_pool, Op.MATMUL: _shape_products,
    Op.SOFTMAX: _shape_choice, Op.WSUM: _shape_products, Op.ARGMAX: _shape_choice, Op.COPY: _shape_elementwise,
    Op.REQUANT: _shape_elementwise,
}


def _check_settings(op: Operation) -> None:
    """Flags, mult, shift and params: only what the operation uses may be set."""
    if op.code in REQUANT_OPS:
        flags_ok = op.flags in (0, RELU, WIDE)
        scale_ok = 1 <= op.mult <= 255 and 1 <= op.shift <= 30
    else:
        flags_ok = op.flags in ((0, CAUSAL) if op.code == Op.SOFTMAX else (0,))
        scale_ok = op.mult == 0 and op.shift == 0
    p0, p1, p2, p3 = op.params
    if op.code == Op.ADD:
        params_ok = 0 <= p0 <= 255 and p1 == 0
    elif op.code in (Op.CONV2D, Op.DWCONV2D):
        params_ok = 1 <= p0 <= 32767 and 0 <= p1 <= 32767
    elif op.code in (Op.MAXPOOL2D, Op.AVGPOOL2D):
        params_ok = 1 <= p0 <= 32767 and 1 <= p1 <= 32767
    else:
        params_ok = p0 == 0 and p1 == 0
    _need(flags_ok and scale_ok and params_ok and p2 == 0 and p3 == 0, Reason.OPERATION,
          f"{op.code.name}: flags, mult, shift or params out of range")


def _overlaps(op: Operation, position: int, a: Tensor, y: Tensor) -> bool:
    """True if this input and the output share memory in a way the kernel can't handle."""
    if a.kind != y.kind or a.offset + a.nbytes <= y.offset or y.offset + y.nbytes <= a.offset:
        return False
    is_data = op.code != Op.LUT or position == 0
    narrower = y.dtype != DType.I16 or a.dtype == DType.I16
    return not (op.code in IN_PLACE_OPS and is_data and a.offset == y.offset and narrower)


def row_bounds(weights: np.ndarray, bias: np.ndarray | None = None) -> np.ndarray:
    """For each output of a LINEAR or convolution the largest size its sum can reach, whatever the input:
    |bias| + 128 * the sizes of the weights of the row. Rows are behind the first index."""
    rows = np.abs(weights.reshape(weights.shape[0], -1).astype(np.int64)).sum(axis=1) * ACTIVATION
    return rows if bias is None else rows + np.abs(bias.astype(np.int64))


def weight_values(program: Program, index: int) -> np.ndarray:
    t = program.tensors[index]
    return unpack(program.weights[t.offset:t.offset + t.nbytes], t.dtype, t.shape)


def sum_bound(program: Program, op: Operation) -> int | None:
    """The largest sum this operation can form (DESIGN.md, section 10); 0 for one that can't come near
    the limit, None if nothing in the file proves a bound. The shapes are already checked."""
    x = [program.tensors[i] for i in op.inputs]
    if op.code in (Op.LINEAR, Op.CONV2D, Op.DWCONV2D):
        if any(t.kind != Kind.WEIGHTS for t in x[1:]):
            return None
        values = [weight_values(program, i) for i in op.inputs[1:]]
        return int(row_bounds(*values).max())
    if op.code == Op.EMBED_SUM:
        if x[1].kind != Kind.WEIGHTS:
            return None
        return x[0].shape[0] * int(np.abs(weight_values(program, op.inputs[1])).max())
    if op.code == Op.AVGPOOL2D:
        return op.params[0] ** 2 * ACTIVATION
    if op.code in (Op.MATMUL, Op.WSUM):
        return x[0].shape[1] * ACTIVATION * ACTIVATION
    return 0


def _check_operation(program: Program, op: Operation) -> None:
    count = len(program.tensors)
    _need(op.code in INPUT_COUNTS, Reason.OPERATION, f"unknown operation {op.code}")
    name = Op(op.code).name
    low, high = INPUT_COUNTS[op.code]
    _need(low <= len(op.inputs) <= high, Reason.OPERATION, f"{name}: wrong number of inputs")
    _need(all(0 <= i < count for i in op.inputs) and 0 <= op.output < count, Reason.OPERATION,
          f"{name}: tensor number out of range")
    _need(len(op.params) == 4, Reason.OPERATION, f"{name}: an operation has four params")
    _check_settings(op)
    x = [program.tensors[i] for i in op.inputs]
    y = program.tensors[op.output]
    _need(y.kind != Kind.WEIGHTS, Reason.OPERATION, f"{name}: an operation can't write into the weights")
    _need(SHAPES[op.code](op, x, y), Reason.SHAPE, f"{name}: dtypes or shapes don't fit")
    _need(not any(_overlaps(op, k, a, y) for k, a in enumerate(x)), Reason.OVERLAP,
          f"{name}: the output overlaps an input")
    worst = sum_bound(program, op)
    _need(worst is not None, Reason.RANGE, f"{name}: the weights have to lie in the file to prove the sums")
    _need(worst <= SUM_LIMIT, Reason.RANGE, f"{name}: a sum could reach {worst:,}, the limit is {SUM_LIMIT:,}")


def _check_tensor(program: Program, index: int, t: Tensor) -> None:
    _need(t.dtype in tuple(DType) and t.kind in tuple(Kind), Reason.TENSOR, f"tensor {index}: unknown dtype or kind")
    _need(1 <= len(t.shape) <= 4 and all(1 <= d <= 0xFFFF for d in t.shape), Reason.TENSOR,
          f"tensor {index}: shape {t.shape} is not 1 to 4 sides of 1 to 65535")
    block = {Kind.ARENA: program.arena_size, Kind.WEIGHTS: len(program.weights), Kind.STATE: program.state_size}
    _need(t.count <= MAX_BYTES * 4 and t.nbytes <= MAX_BYTES and 0 <= t.offset <= block[t.kind] - t.nbytes,
          Reason.TENSOR, f"tensor {index} does not lie inside its block")


def validate(program: Program) -> Program:
    """Raises FormatError if the program may not run. Returns the program."""
    p = program
    _need(len(p.tensors) <= 0xFFFF and len(p.ops) <= 0xFFFF and len(p.inputs) <= 255 and len(p.outputs) <= 255,
          Reason.HEADER, "too many tensors, operations, inputs or outputs")
    size = 32 + 2 * (len(p.inputs) + len(p.outputs)) + 20 * len(p.tensors) + 24 * len(p.ops) + len(p.weights)
    size += 12 * len(p.learn)
    _need(size <= MAX_BYTES, Reason.SIZE, "the file would be larger than 16 MB")
    _need(0 <= p.arena_size <= MAX_BYTES and 0 <= p.state_size <= MAX_BYTES, Reason.HEADER,
          "arena or state larger than 16 MB")
    for index, tensor in enumerate(p.tensors):
        _check_tensor(p, index, tensor)
    for index in p.inputs:
        _need(0 <= index < len(p.tensors) and p.tensors[index].kind == Kind.ARENA, Reason.IO,
              "an input has to be a tensor in the arena")
    for index in p.outputs:
        _need(0 <= index < len(p.tensors) and p.tensors[index].kind != Kind.WEIGHTS, Reason.IO,
              "an output has to be a tensor in the arena or the state")
    for op in p.ops:
        _check_operation(p, op)
    from .learn_checks import check_learn

    check_learn(p)
    return p
