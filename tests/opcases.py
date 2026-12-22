"""Small programs with results worked out by hand. test_interp runs them in Python, test_runtime in C."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from waggle.export.graph import CAUSAL, RELU, WIDE, DType, Kind, Op, Operation, Program, Tensor, assemble

I8, I16, I24, U8, I4, T2 = DType.I8, DType.I16, DType.I24, DType.U8, DType.I4, DType.T2


class Case(NamedTuple):
    name: str
    program: Program
    inputs: tuple
    expected: list


def single(name, code, xs, out, expected, **settings) -> Case:
    """One operation. `xs` are (dtype, values, is_weight); `out` is (dtype, shape)."""
    tensors, values, inputs, data = [], {}, [], []
    for i, (dtype, numbers, is_weight) in enumerate(xs):
        array = np.asarray(numbers, dtype=np.int64)
        tensors.append(Tensor(dtype, array.shape, Kind.WEIGHTS if is_weight else Kind.ARENA))
        if is_weight:
            values[i] = array
        else:
            inputs.append(i)
            data.append(array)
    tensors.append(Tensor(*out))
    op = Operation(code, tuple(range(len(xs))), len(xs), **settings)
    program = assemble(tensors, [op], inputs, [len(xs)], values)
    return Case(name, program, tuple(data), np.asarray(expected).tolist())


def x(dtype, numbers):
    return dtype, numbers, False


def w(dtype, numbers):
    return dtype, numbers, True


def _linear_cases() -> list[Case]:
    one = {"mult": 1, "shift": 1}
    return [
        # sums -3, -1, 1, 3, halved with + half and rounded down: -1, 0, 1, 2
        single("requant rounds down", Op.REQUANT, [x(I8, [-3, -1, 1, 3, -4])], (I8, (5,)),
               [-1, 0, 1, 2, -2], **one),
        single("requant saturates", Op.REQUANT, [x(I16, [300, -300, 127, -128])], (I8, (4,)),
               [127, -127, 127, -127], mult=2, shift=1),
        single("requant relu", Op.REQUANT, [x(I8, [-9, 9])], (I8, (2,)), [0, 5], flags=RELU, **one),
        single("requant wide", Op.REQUANT, [x(I16, [30000, -30000, 200])], (I16, (3,)),
               [32767, -32767, 400], flags=WIDE, mult=4, shift=1),
        single("linear", Op.LINEAR, [x(I8, [1, 2, 3]), w(I8, [[1, 1, 1], [-1, -1, -1]]), w(I24, [10, -10])],
               (I8, (2,)), [8, -8], **one),
        single("linear without bias, two rows", Op.LINEAR, [x(I8, [[1, 2], [3, 4]]), w(I8, [[2, 2]])],
               (I8, (2, 1)), [[3], [7]], **one),
        # 300 * 127 * 127 = 4,838,700 is past the 22 bits the exporter allows: cut to 4,194,303 first (not 74)
        single("linear sum past the limit", Op.LINEAR, [x(I8, [127] * 300), w(I8, [[127] * 300])], (I8, (1,)),
               [64], mult=1, shift=16),
        single("linear large bias", Op.LINEAR, [x(I8, [1]), w(I8, [[1]]), w(I24, [-4000000])], (I8, (1,)),
               [-122], mult=1, shift=15),
        # 1*7 - 7*2 + 3*3 = 2 and -1*1 + 0 + 2*3 = 5; three weights need two bytes
        single("linear I4, odd row", Op.LINEAR, [x(I8, [1, 2, 3]), w(I4, [[7, -7, 3], [-1, 0, 2]])],
               (I8, (2,)), [1, 3], **one),
        # five T2 weights need two bytes: 10 - 20 + 0 + 40 - 50 = -20 and -10 + 0 + 0 + 0 + 50 = 40
        single("linear T2, odd row", Op.LINEAR,
               [x(I8, [10, 20, 30, 40, 50]), w(T2, [[1, -1, 0, 1, -1], [-1, 0, 0, 0, 1]])],
               (I8, (2,)), [-10, 20], **one),
    ]


def _token_cases() -> list[Case]:
    table = w(I8, [[1, 2], [3, 4], [-5, -6]])
    ramp = [max(-127, min(127, 2 * v)) for v in range(-128, 128)]
    return [
        single("embed", Op.EMBED, [x(U8, [2, 0]), table], (I8, (2, 2)), [[-5, -6], [1, 2]]),
        single("embed sum", Op.EMBED_SUM, [x(U8, [2, 2, 1]), table], (I8, (2,)), [-3, -4], mult=1, shift=1),
        single("lut", Op.LUT, [x(I8, [-128, -1, 0, 100]), w(I8, ramp)], (I8, (4,)), [-127, -2, 0, 127]),
        # (a*3 + b*1 + 2) >> 2: (-3 - 2 + 2) >> 2 = -1, (381 + 127 + 2) >> 2 = 127
        single("add", Op.ADD, [x(I8, [-1, 127]), x(I8, [-2, 127])], (I8, (2,)), [-1, 127],
               mult=3, shift=2, params=(1,)),
        single("add ignoring b", Op.ADD, [x(I8, [6, -6]), x(I8, [100, 100])], (I8, (2,)), [3, -3],
               mult=1, shift=1),
        single("mul", Op.MUL, [x(I8, [-3, 11]), x(I8, [1, -11])], (I8, (2,)), [-1, -60], mult=1, shift=1),
        single("concat", Op.CONCAT, [x(I8, [[1], [2]]), x(I8, [[3, 4], [5, 6]]), x(I8, [[7], [8]])],
               (I8, (2, 4)), [[1, 3, 4, 7], [2, 5, 6, 8]]),
    ]


def _picture_cases() -> list[Case]:
    image = x(I8, [[[1], [2]], [[3], [4]]])
    two = x(I8, [[[1, -1], [2, -2]], [[3, -3], [4, -4]]])
    one = {"mult": 1, "shift": 1}
    return [
        # a 2x2 kernel of ones with padding 1: each output is the sum of what it covers, halved
        single("conv2d", Op.CONV2D, [image, w(I8, [[[[1], [1]], [[1], [1]]]])], (I8, (3, 3, 1)),
               [[[1], [2], [1]], [[2], [5], [3]], [[2], [4], [2]]], params=(1, 1), **one),
        single("conv2d I4 stride", Op.CONV2D, [two, w(I4, [[[[1, 0], [0, 1]], [[2, 0], [0, -1]]]]), w(I24, [1])],
               (I8, (1, 1, 1)), [[[5]]], params=(2, 0), **one),
        single("dwconv2d", Op.DWCONV2D, [two, w(T2, [[[1, 1], [1, 1]], [[-1, 0], [0, 0]]])], (I8, (1, 1, 2)),
               [[[5, 1]]], params=(1, 0), **one),
        single("maxpool", Op.MAXPOOL2D, [two], (I8, (1, 1, 2)), [[[4, -1]]], params=(2, 2)),
        single("avgpool", Op.AVGPOOL2D, [two], (I8, (1, 1, 2)), [[[5, -5]]], params=(2, 2), **one),
    ]


def _attention_cases() -> list[Case]:
    halve = [255 >> min(i, 8) for i in range(256)]    # e[0] = 255, e[1] = 127, e[2] = 63
    one = {"mult": 1, "shift": 1}
    return [
        single("matmul", Op.MATMUL, [x(I8, [[1, 2], [3, 4]]), x(I8, [[5, 6], [-7, -8]])], (I8, (2, 2)),
               [[9, -11], [20, -26]], **one),
        single("wsum", Op.WSUM, [x(I8, [[1, 2], [3, 4]]), x(I8, [[5], [-7]])], (I8, (2, 1)),
               [[-4], [-6]], **one),
        # u = 127, 255: (127*127 + 191) // 382 = 42 and (255*127 + 191) // 382 = 85
        single("softmax", Op.SOFTMAX, [x(I8, [[-1, 0]]), w(U8, halve)], (I8, (1, 2)), [[42, 85]]),
        single("softmax causal", Op.SOFTMAX, [x(I8, [[0, 9], [3, 3]]), w(U8, halve)], (I8, (2, 2)),
               [[127, 0], [64, 64]], flags=CAUSAL),
        single("softmax of an empty table", Op.SOFTMAX, [x(I8, [1, 2]), w(U8, [0] * 256)], (I8, (2,)), [0, 0]),
        single("argmax takes the first", Op.ARGMAX, [x(I8, [[1, 5, 5], [-3, -9, -2]])], (U8, (2,)), [1, 2]),
        single("argmax wide", Op.ARGMAX, [x(I16, [-1000, 1000, 999])], (U8, (1,)), [1]),
        single("copy packed", Op.COPY, [x(I4, [[1, -2, 3]])], (I4, (1, 3)), [[1, -2, 3]]),
    ]


def all_cases() -> list[Case]:
    return _linear_cases() + _token_cases() + _picture_cases() + _attention_cases()


def counter() -> Program:
    """state = state + input, so that the state shows between calls."""
    tensors = [Tensor(I8, (2,)), Tensor(I8, (2,), Kind.STATE), Tensor(I8, (2,))]
    ops = [Operation(Op.ADD, (0, 1), 2, mult=2, shift=1, params=(2,)), Operation(Op.COPY, (2,), 1)]
    return assemble(tensors, ops, [0], [2])
