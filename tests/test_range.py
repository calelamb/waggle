"""The load-time proof that no sum leaves 22 bits (DESIGN.md, section 10): just inside and just outside, for
every operation of its table. C and Python accept and refuse the same files."""

import ctypes
import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runtime import host  # noqa: E402
from waggle import interp  # noqa: E402
from waggle.export.checks import SUM_LIMIT, FormatError, Reason  # noqa: E402
from waggle.export.fileformat import encode, from_bytes  # noqa: E402
from waggle.export.graph import DType, Kind, Op, Operation, Program, Tensor, assemble, pack  # noqa: E402

I8, I24, U8, I4, T2 = DType.I8, DType.I24, DType.U8, DType.I4, DType.T2


def program(code: Op, xs: list, out: tuple, **settings) -> Program:
    """One operation. `xs` are (dtype, shape, values); values None: an input in the arena."""
    tensors, values, inputs = [], {}, []
    for i, (dtype, shape, numbers) in enumerate(xs):
        tensors.append(Tensor(dtype, shape, Kind.ARENA if numbers is None else Kind.WEIGHTS))
        if numbers is None:
            inputs.append(i)
        else:
            values[i] = numbers
    tensors.append(Tensor(I8, out))
    if code not in (Op.EMBED, Op.SOFTMAX):
        settings = {"mult": 3, "shift": 16, **settings}
    op = Operation(code, tuple(range(len(xs))), len(xs), **settings)
    return assemble(tensors, [op], inputs, [len(xs)], values)


def row(size: int, step: int) -> np.ndarray:
    """Numbers of size `step` and one rest, whose sizes add up to `size`."""
    full, rest = divmod(size, step)
    return np.array([step] * full + ([rest] if rest else []))


def linear(dtype: DType, weights: np.ndarray, bias: int | None) -> Program:
    n = len(weights)
    xs = [(I8, (n,), None), (dtype, (1, n), weights[None])]
    if bias is not None:
        xs.append((I24, (1,), np.array([bias])))
    return program(Op.LINEAR, xs, (1,))


def conv(dtype: DType, weights: np.ndarray, bias: int) -> Program:
    n = len(weights)
    xs = [(I8, (1, n, 1), None), (dtype, (1, 1, n, 1), weights.reshape(1, 1, n, 1)), (I24, (1,), np.array([bias]))]
    return program(Op.CONV2D, xs, (1, 1, 1), params=(1, 0))


def depthwise(dtype: DType, weights: np.ndarray, bias: int) -> Program:
    n = len(weights)
    two = np.stack([np.zeros(n, int), weights])    # only the second channel is near the bound
    xs = [(I8, (1, n, 2), None), (dtype, (2, 1, n), two.reshape(2, 1, n)), (I24, (2,), np.array([0, bias]))]
    return program(Op.DWCONV2D, xs, (1, 1, 2), params=(1, 0))


def embed_sum(t: int, largest: int) -> Program:
    table = np.array([[1], [largest]])
    return program(Op.EMBED_SUM, [(U8, (t,), None), (I8, (2, 1), table)], (1,))


def avgpool(size: int) -> Program:
    return program(Op.AVGPOOL2D, [(I8, (size, size, 1), None)], (1, 1, 1), params=(size, 1))


def matmul(k: int) -> Program:
    return program(Op.MATMUL, [(I8, (1, k), None), (I8, (1, k), None)], (1, 1))


def wsum(k: int) -> Program:
    return program(Op.WSUM, [(I8, (1, k), None), (I8, (k, 1), None)], (1, 1))


def pairs() -> list[tuple[str, Program, Program]]:
    """(name, the largest that is accepted, the smallest that is refused)."""
    found = []
    for name, make in (("linear", linear), ("conv2d", conv), ("dwconv2d", depthwise)):
        for dtype, step in ((I8, 127), (I4, 7), (T2, 1)):
            weights = -row(1000, step)
            edge = SUM_LIMIT - 1000 * 128
            found.append((f"{name} {dtype.name} bias", make(dtype, weights, edge), make(dtype, weights, edge + 1)))
            found.append((f"{name} {dtype.name} negative bias", make(dtype, weights, -edge),
                          make(dtype, weights, -edge - 1)))
    found.append(("linear without bias", linear(I8, row(32767, 127), None), linear(I8, row(32768, 127), None)))
    found.append(("linear -128 counts as 128", linear(I8, -row(32640, 128), None), linear(I8, -row(32768, 128), None)))
    found.append(("embed sum", embed_sum(32767, -128), embed_sum(32768, -128)))
    found.append(("embed sum of 127", embed_sum(33026, 127), embed_sum(33027, 127)))
    found.append(("avgpool", avgpool(181), avgpool(182)))
    found.append(("matmul", matmul(255), matmul(256)))
    found.append(("wsum", wsum(255), wsum(256)))
    return found


def c_reason(data: bytes) -> int:
    try:
        host.Model(data)
    except host.WaggleError as error:
        return error.reason
    return 0


def python_reason(data: bytes) -> int:
    try:
        from_bytes(data)
    except FormatError as error:
        return int(error.reason)
    return 0


class Bounds(unittest.TestCase):
    def test_just_inside_and_just_outside(self) -> None:
        for name, inside, outside in pairs():
            with self.subTest(name):
                good, bad = encode(inside), encode(outside)
                self.assertEqual((c_reason(good), python_reason(good)), (0, 0))
                self.assertEqual((c_reason(bad), python_reason(bad)), (Reason.RANGE, Reason.RANGE))
                with self.assertRaises(FormatError):
                    outside.to_bytes()
                with self.assertRaises(FormatError):
                    interp.Interpreter(outside)

    def test_the_worst_inputs_give_the_same_bytes(self) -> None:
        """-128 in every activation: the largest sums an accepted file can form."""
        for name, inside, _ in pairs():
            with self.subTest(name):
                model, machine = host.Model(inside.to_bytes()), interp.Interpreter(inside)
                inputs = [np.full(inside.tensors[i].shape, 1 if inside.tensors[i].dtype == U8 else -128)
                          for i in inside.inputs]
                model.run(*(pack(v, inside.tensors[i].dtype) for i, v in zip(inside.inputs, inputs)))
                machine.run(*inputs)
                self.assertEqual(model.output(), machine.tensor_bytes(inside.outputs[0]))

    def test_padding_of_packed_rows_is_not_counted(self) -> None:
        """Rows of 1 to 9 packed numbers at the limit, their unused codes set to the largest code: C and Python
        still accept the row, and refuse it with a bias one larger. The C reads packed rows a byte at a time."""
        for dtype, top, code in ((I4, 8, 8), (T2, 2, 2)):
            per = 2 if dtype == I4 else 4
            for n in range(1, 10):
                with self.subTest(f"{dtype.name} n={n}"):
                    weights = np.full((2, n), -top)
                    edge = SUM_LIMIT - 128 * top * n
                    found = []
                    for bias in (edge, edge + 1):
                        xs = [(I8, (n,), None), (dtype, (2, n), weights), (I24, (2,), np.array([0, bias]))]
                        prog = program(Op.LINEAR, xs, (2,))
                        stride, at = -(-n // per), prog.tensors[1].offset
                        data = bytearray(prog.weights)
                        for r in range(2):
                            for slot in range(n, stride * per):       # every code after the n-th
                                byte, bits = at + r * stride + slot // per, (slot % per) * (8 // per)
                                data[byte] |= code << bits
                        found.append(encode(replace(prog, weights=bytes(data))))
                    self.assertEqual((c_reason(found[0]), python_reason(found[0])), (0, 0))
                    self.assertEqual((c_reason(found[1]), python_reason(found[1])), (Reason.RANGE, Reason.RANGE))

    def test_weights_outside_of_the_file_prove_nothing(self) -> None:
        for code, table in ((Op.LINEAR, (I8, (1, 3), None)), (Op.EMBED_SUM, (I8, (2, 3), None))):
            first = (I8, (3,), None) if code == Op.LINEAR else (U8, (3,), None)
            data = encode(program(code, [first, table], (1,) if code == Op.LINEAR else (3,)))
            self.assertEqual((c_reason(data), python_reason(data)), (Reason.RANGE, Reason.RANGE))
        for dtype, kind in ((I24, Kind.STATE), (I24, Kind.ARENA)):
            good = linear(I8, np.array([1, 1]), 5)
            moved = replace(good.tensors[2], kind=kind, offset=0)
            moved_program = replace(good, tensors=good.tensors[:2] + (moved,) + good.tensors[3:],
                                    arena_size=64, state_size=3)
            data = encode(moved_program)
            self.assertEqual(c_reason(data), python_reason(data))
            self.assertNotEqual(c_reason(data), 0)

    def test_the_clamp_is_still_there_as_a_second_wall(self) -> None:
        class Scale(ctypes.Structure):
            _fields_ = [("low", ctypes.c_int16), ("high", ctypes.c_int16), ("mult", ctypes.c_uint8),
                        ("shift", ctypes.c_uint8), ("wide", ctypes.c_uint8)]

        requant = host._library()[0].wgl_requant
        requant.restype, requant.argtypes = ctypes.c_int32, [ctypes.c_int32, ctypes.POINTER(Scale)]
        scale = Scale(-127, 127, 1, 16, 0)
        operation = Operation(Op.REQUANT, (0,), 1, mult=1, shift=16)
        for value, expected in ((5_000_000, 64), (-5_000_000, -64)):
            self.assertEqual(requant(value, scale), expected)
            self.assertEqual(int(interp.requant(np.array(value), operation)), expected)


if __name__ == "__main__":
    unittest.main()
