"""The learn memory as bytes (DESIGN.md, section 11): where everything lies, how a fresh one looks, whether a
saved one is allowed, and a new program with what was learned written into it.

steps u32, skipped u32, receipt u32, then for each record W i8[out, n], M i16[out, n], B i24[out], G i8[out].
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .checks import SUM_LIMIT, FormatError, Reason, row_bounds, validate, weight_values
from .graph import DType, Program, pack, unpack

HEAD = 12                      # steps, skipped, receipt
MASTER_LIMIT = 32639
BIAS_LIMIT = (1 << 23) - 1


@dataclass(frozen=True)
class Layer:
    """Record k with the shape of its weights and the places of its four parts in the block."""

    op: int
    out: int
    n: int
    w_at: int
    m_at: int
    b_at: int
    g_at: int


def layout(program: Program) -> tuple[Layer, ...]:
    layers, at = [], HEAD
    for r in program.learn:
        out, n = program.tensors[program.ops[r.op].inputs[1]].shape
        count = out * n
        layers.append(Layer(r.op, out, n, at, at + count, at + 3 * count, at + 3 * count + 3 * out))
        at += 3 * count + 4 * out
    return tuple(layers)


def block_size(program: Program) -> int:
    layers = layout(program)
    return layers[-1].g_at + layers[-1].out if layers else 0


def fresh_block(program: Program) -> bytes:
    """What wgl_learn_start writes."""
    parts = [bytes(HEAD)]
    for layer in layout(program):
        _, w, b = program.ops[layer.op].inputs
        weights = weight_values(program, w)
        parts += [pack(weights, DType.I8), pack(weights * 256, DType.I16), pack(weight_values(program, b), DType.I24),
                  bytes(layer.out)]
    return b"".join(parts)


def read_rows(block: bytes, layer: Layer) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(W, M, B) of one record as whole numbers."""
    shape, count = (layer.out, layer.n), layer.out * layer.n
    return (unpack(block[layer.w_at:layer.w_at + count], DType.I8, shape),
            unpack(block[layer.m_at:layer.m_at + 2 * count], DType.I16, shape),
            unpack(block[layer.b_at:layer.b_at + 3 * layer.out], DType.I24, (layer.out,)))


def check_block(program: Program, block: bytes) -> None:
    """Raises FormatError(LEARN) if wgl_learn_resume would refuse this block."""
    def need(condition: bool, message: str) -> None:
        if not condition:
            raise FormatError(Reason.LEARN, message)

    need(bool(program.learn), "this program has nothing to learn")
    need(len(block) == block_size(program), f"the block of this program has {block_size(program)} bytes")
    for layer in layout(program):
        w, m, b = read_rows(block, layer)
        need(bool(np.all(np.abs(m) <= MASTER_LIMIT)), "a master weight is out of range")
        need(np.array_equal(w, (m + 128) >> 8), "the weights don't belong to the master weights")
        need(bool(np.all(np.abs(b) <= BIAS_LIMIT)), "a bias is out of range")
        need(int(row_bounds(w, b).max()) <= SUM_LIMIT, "a row could make a sum pass the limit")


def _sharers(program: Program, index: int) -> int:
    """How many places of the program read bytes of the weights that tensor `index` holds."""
    mine = program.tensors[index]
    reads = [i for op in program.ops for i in op.inputs] + [r.table for r in program.learn if r.table != 0xFFFF]
    return sum(1 for i in reads if (t := program.tensors[i]).kind == mine.kind
               and t.offset < mine.offset + mine.nbytes and mine.offset < t.offset + t.nbytes)


def with_learned(program: Program, block: bytes) -> Program:
    """A new program whose trainable weights and biases are the learned ones. It can go on learning.

    Raises FormatError(LEARN) if the block is not one of this program, or if the weights to replace are
    also read by something else (the exporter never shares them).
    """
    program = validate(program)
    block = bytes(block)
    check_block(program, block)
    weights = bytearray(program.weights)
    for layer in layout(program):
        _, w_index, b_index = program.ops[layer.op].inputs
        parts = ((w_index, layer.w_at), (b_index, layer.b_at))
        for index, at in parts:
            t = program.tensors[index]
            if _sharers(program, index) != 1:
                raise FormatError(Reason.LEARN, "trainable weights are shared, they can't be replaced")
            weights[t.offset:t.offset + t.nbytes] = block[at:at + t.nbytes]
    return validate(replace(program, weights=bytes(weights)))
