"""A small learnable program and ways to break it, for the tests of learning."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from waggle.export.graph import (RELU, DType, Kind, LearnRecord, Op, Operation, Program, Tensor,
                                 assemble)

I8, I24, U8, I4 = DType.I8, DType.I24, DType.U8, DType.I4


def two_layers(**changes) -> Program:
    """x[4] -> LINEAR relu [3] -> LINEAR [2], both learning. Tensors: 0 x, 1 W0, 2 b0, 3 h, 4 W1, 5 b1,
    6 z, 7 table. `changes` replace parts before the program is put together."""
    parts = {
        "tensors": [Tensor(I8, (4,)), Tensor(I8, (3, 4), Kind.WEIGHTS), Tensor(I24, (3,), Kind.WEIGHTS),
                    Tensor(I8, (3,)), Tensor(I8, (2, 3), Kind.WEIGHTS), Tensor(I24, (2,), Kind.WEIGHTS),
                    Tensor(I8, (2,)), Tensor(U8, (256,), Kind.WEIGHTS)],
        "ops": [Operation(Op.LINEAR, (0, 1, 2), 3, RELU, 8, 3), Operation(Op.LINEAR, (3, 4, 5), 6, 0, 8, 3)],
        "values": {1: np.arange(12).reshape(3, 4) * 9 - 50, 2: np.array([100, -100, 7]),
                   4: np.array([[30, -40, 50], [-60, 70, 80]]), 5: np.array([5, -5]),
                   7: np.rint(255 * np.exp(-np.arange(256) / 20)).astype(int)},
        "records": [LearnRecord(0, w_mult=90, w_shift=8, b_mult=90, b_shift=6),
                    LearnRecord(1, 7, 90, 8, 90, 6, back_mult=40, back_shift=8)],
        "inputs": [0], "outputs": [6], "aliases": {},
    }
    parts.update(changes)
    return assemble(parts["tensors"], parts["ops"], parts["inputs"], parts["outputs"], parts["values"],
                    parts["aliases"], parts["records"])


def record(program: Program, k: int, **changes) -> Program:
    records = list(program.learn)
    records[k] = replace(records[k], **changes)
    return replace(program, learn=tuple(records))


def tensor(program: Program, i: int, **changes) -> Program:
    tensors = list(program.tensors)
    tensors[i] = replace(tensors[i], **changes)
    return replace(program, tensors=tuple(tensors))


def operation(program: Program, i: int, **changes) -> Program:
    ops = list(program.ops)
    ops[i] = replace(ops[i], **changes)
    return replace(program, ops=tuple(ops))


def poked(program: Program, tensor_index: int, at: int, value: int) -> Program:
    weights = bytearray(program.weights)
    weights[program.tensors[tensor_index].offset + at] = value
    return replace(program, weights=bytes(weights))


def refused_files() -> dict[str, Program]:
    """Every check of section 11 broken once. All of them are WGL_E_LEARN."""
    good = two_layers()
    base = list(good.tensors)
    found = {
        "reserved not zero": record(good, 0, reserved=1),
        "operation out of range": record(good, 1, op=2),
        "records out of order": replace(good, learn=good.learn[::-1]),
        "the same record twice": replace(good, learn=(good.learn[0], good.learn[0])),
        "w_mult 0": record(good, 0, w_mult=0),
        "w_shift 0": record(good, 0, w_shift=0),
        "w_shift 16": record(good, 1, w_shift=16),
        "b_mult 0": record(good, 1, b_mult=0),
        "b_shift 16": record(good, 0, b_shift=16),
        "back_mult in the first": record(good, 0, back_mult=1),
        "back_shift in the first": record(good, 0, back_shift=1),
        "no back_mult": record(good, 1, back_mult=0),
        "back_shift 23": record(good, 1, back_shift=23),
        "a table too early": record(good, 0, table=7),
        "no table": record(good, 1, table=0xFFFF),
        "table out of range": record(good, 1, table=8),
        "table of another shape": record(good, 1, table=1),
        "table starts with 0": poked(good, 7, 0, 0),
        "weight -128": poked(good, 4, 2, 0x80),
        "weight -128, first of the first layer": poked(good, 1, 0, 0x80),
        "weight -128, last of the first layer": poked(good, 1, 11, 0x80),
        "weight -128, first of the last layer": poked(good, 4, 0, 0x80),
        "weight -128, last of the last layer": poked(good, 4, 5, 0x80),
        "nine records": replace(good, learn=good.learn[:1] * 9),
        "relu on the logits": operation(good, 1, flags=RELU),
        "logits lead nowhere": replace(good, outputs=(3,)),
        "int4 weights": tensor(good, 1, dtype=I4),
        "no bias": operation(good, 0, inputs=(0, 1)),
        "not a linear": two_layers(
            tensors=list(good.tensors) + [Tensor(I8, (4,))],
            ops=[Operation(Op.REQUANT, (0,), 8, 0, 1, 1), *good.ops],
            records=[replace(good.learn[0], op=0), replace(good.learn[1], op=2)]),
    }
    spare = tensor(replace(good, tensors=good.tensors + (Tensor(I8, (3,)),), arena_size=64), 8, offset=40)
    found["no chain"] = replace(operation(spare, 1, inputs=(8, 4, 5)), learn=good.learn)
    two_rows = assemble([Tensor(I8, (2, 4)), *base[1:3], Tensor(I8, (2, 3)), base[7]],
                        [Operation(Op.LINEAR, (0, 1, 2), 3, 0, 8, 3)], [0], [3],
                        {1: np.ones((3, 4)), 2: np.zeros(3), 4: np.full(256, 1)},
                        learn=[LearnRecord(0, 4)])
    found["input with rows"] = two_rows
    found.update(overwriting())
    found.update(too_many_outputs())
    return found


def overwriting() -> dict[str, Program]:
    """A later operation writes into what learning still reads: the input, the hidden value, the logits."""
    good = two_layers()
    found = {}
    for name, target in (("input", 0), ("hidden value", 3), ("logits", 6)):
        count = good.tensors[target].count
        spare = len(good.tensors)
        program = replace(good, tensors=good.tensors + (Tensor(I8, (count,), Kind.ARENA, 40),
                                                        Tensor(I8, (count,), Kind.ARENA, good.tensors[target].offset)),
                          ops=good.ops + (Operation(Op.COPY, (spare,), spare + 1),), arena_size=64)
        found[f"written over: {name}"] = program
    return found


def too_many_outputs() -> dict[str, Program]:
    """The second record hands a gradient back, so it may not have 257 outputs."""
    tensors = [Tensor(I8, (2,)), Tensor(I8, (3, 2), Kind.WEIGHTS), Tensor(I24, (3,), Kind.WEIGHTS), Tensor(I8, (3,)),
               Tensor(I8, (257, 3), Kind.WEIGHTS), Tensor(I24, (257,), Kind.WEIGHTS), Tensor(I8, (257,)),
               Tensor(U8, (256,), Kind.WEIGHTS)]
    values = {1: np.ones((3, 2)), 2: np.zeros(3), 4: np.ones((257, 3)), 5: np.zeros(257), 7: np.full(256, 1)}
    ops = [Operation(Op.LINEAR, (0, 1, 2), 3, 0, 1, 1), Operation(Op.LINEAR, (3, 4, 5), 6, 0, 1, 1)]
    records = [LearnRecord(0), LearnRecord(1, 7, back_mult=1, back_shift=1)]
    return {"257 outputs hand back": assemble(tensors, ops, [0], [6], values, learn=records)}
