"""The .wgl file: writer and strict reader (DESIGN.md, section 6)."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

from .checks import MAX_BYTES, FormatError, Reason, validate
from .graph import DType, Kind, Op, Operation, Program, Tensor

MAGIC = b"WGL1"
HEADER = struct.Struct("<4sHHIIIIIBBH")
TENSOR = struct.Struct("<BBBB4HIf")
OPERATION = struct.Struct("<BBBB4HHBB4h")
NONE = 0xFFFF


def _tensor_bytes(t: Tensor) -> bytes:
    shape = t.shape + (1,) * (4 - len(t.shape))
    return TENSOR.pack(t.dtype, t.kind, len(t.shape), 0, *shape, t.offset, t.scale)


def _operation_bytes(op: Operation) -> bytes:
    inputs = op.inputs + (NONE,) * (4 - len(op.inputs))
    return OPERATION.pack(op.code, op.flags, len(op.inputs), op.shift, *inputs, op.output, op.mult, 0, *op.params)


def encode(program: Program) -> bytes:
    """Writes the program as it is, without checking it. Use `to_bytes` unless you want a broken file."""
    p = program
    numbers = p.inputs + p.outputs
    body = b"".join([
        struct.pack(f"<{len(numbers)}H", *numbers),
        *(_tensor_bytes(t) for t in p.tensors),
        *(_operation_bytes(op) for op in p.ops),
    ])
    header = HEADER.pack(MAGIC, len(p.tensors), len(p.ops), p.arena_size, p.state_size, HEADER.size + len(body),
                         len(p.weights), zlib.crc32(body + p.weights), len(p.inputs), len(p.outputs), 0)
    return header + body + p.weights


def to_bytes(program: Program) -> bytes:
    return encode(validate(program))


def _need(condition: bool, reason: Reason, message: str) -> None:
    if not condition:
        raise FormatError(reason, message)


def _read_tensor(data: bytes, at: int) -> Tensor:
    dtype, kind, ndim, zero, *shape, offset, scale = TENSOR.unpack_from(data, at)
    _need(dtype <= DType.T2 and kind <= Kind.STATE and 1 <= ndim <= 4 and zero == 0, Reason.TENSOR,
          "unknown dtype, kind or number of dimensions")
    _need(all(d == 1 for d in shape[ndim:]), Reason.TENSOR, "unused dimensions have to be 1")
    return Tensor(DType(dtype), tuple(shape[:ndim]), Kind(kind), offset, scale)


def _read_operation(data: bytes, at: int) -> Operation:
    code, flags, count, shift, *rest = OPERATION.unpack_from(data, at)
    inputs, output, mult, zero, params = rest[:4], rest[4], rest[5], rest[6], rest[7:]
    _need(code in tuple(Op) and count <= 4 and zero == 0, Reason.OPERATION, "unknown operation or too many inputs")
    _need(all((n == NONE) == (i >= count) for i, n in enumerate(inputs)), Reason.OPERATION,
          "the inputs don't match their count")
    return Operation(Op(code), tuple(inputs[:count]), output, flags, shift, mult, tuple(params))


def from_bytes(data: bytes) -> Program:
    """Reads and checks a .wgl file. Raises FormatError with a reason for anything that is wrong."""
    _need(HEADER.size <= len(data) <= MAX_BYTES, Reason.SIZE, "shorter than a header or larger than 16 MB")
    magic, tensors, ops, arena, state, start, size, crc, ins, outs, zero = HEADER.unpack_from(data)
    _need(magic == MAGIC, Reason.MAGIC, "not a WGL1 file")
    tensor_at = HEADER.size + 2 * (ins + outs)
    op_at = tensor_at + TENSOR.size * tensors
    _need(zero == 0 and start == op_at + OPERATION.size * ops, Reason.HEADER, "the header doesn't add up")
    _need(start <= len(data) and size == len(data) - start, Reason.SIZE, "the file has the wrong length")
    _need(zlib.crc32(data[HEADER.size:]) == crc, Reason.CRC, "the file is damaged (CRC)")
    numbers = struct.unpack_from(f"<{ins + outs}H", data, HEADER.size)
    program = Program(
        tensors=tuple(_read_tensor(data, tensor_at + TENSOR.size * i) for i in range(tensors)),
        ops=tuple(_read_operation(data, op_at + OPERATION.size * i) for i in range(ops)),
        inputs=numbers[:ins],
        outputs=numbers[ins:],
        weights=bytes(data[start:]),
        arena_size=arena,
        state_size=state,
    )
    return validate(program)


def load(path: str | Path) -> Program:
    return from_bytes(Path(path).read_bytes())
