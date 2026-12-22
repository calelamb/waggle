import struct
import tempfile
import unittest
import zlib
from dataclasses import replace
from pathlib import Path

import numpy as np

from opcases import I4, I8, I16, I24, T2, U8, all_cases, counter
from randprog import Generator
from waggle.export.checks import FormatError, Reason, validate
from waggle.export.fileformat import encode, from_bytes, load
from waggle.export.graph import Kind, Op, Operation, Tensor, assemble, pack, unpack
from waggle.export.memory import lifetimes


class Packing(unittest.TestCase):
    def test_bytes(self) -> None:
        self.assertEqual(pack(np.array([-2]), I16), b"\xfe\xff")
        self.assertEqual(pack(np.array([-2, 0x10203]), I24), b"\xfe\xff\xff\x03\x02\x01")
        # odd rows of I4 and T2 start on a new byte; the first number is in the lowest bits
        self.assertEqual(pack(np.array([[1, -1, 7], [2, 3, 4]]), I4), b"\xf1\x07\x32\x04")
        self.assertEqual(pack(np.array([[1, -1, 0, 1, -1]]), T2), bytes([0b01001101, 0b11]))

    def test_there_and_back(self) -> None:
        rng = np.random.default_rng(1)
        for dtype in (I8, I16, I24, U8, I4, T2):
            for shape in ((1,), (5,), (3, 7), (2, 3, 3)):
                low, high = {I8: (-128, 128), I16: (-32768, 32768), I24: (-8388608, 8388608), U8: (0, 256),
                             I4: (-8, 8), T2: (-2, 2)}[dtype]
                values = rng.integers(low, high, size=shape)
                data = pack(values, dtype)
                self.assertEqual(len(data), Tensor(dtype, shape).nbytes, (dtype, shape))
                np.testing.assert_array_equal(unpack(data, dtype, shape), values)

    def test_values_that_do_not_fit(self) -> None:
        for values, dtype in (([128], I8), ([8], I4), ([2], T2), ([-1], U8), ([0.5], I8)):
            with self.assertRaises(ValueError):
                pack(np.array(values), dtype)


class Memory(unittest.TestCase):
    def test_a_chain_reuses_places(self) -> None:
        tensors = [Tensor(I8, (100,)) for _ in range(6)]
        ops = [Operation(Op.REQUANT, (i,), i + 1, mult=1, shift=1) for i in range(5)]
        self.assertEqual(assemble(tensors, ops, [0], [5]).arena_size, 200)

    def test_tensors_alive_together_never_overlap(self) -> None:
        for seed in range(300):
            generator = Generator(seed)
            p = generator.program()
            spans = lifetimes(p.tensors, p.ops, p.inputs, p.outputs, generator.aliases)
            placed = [(p.tensors[i].offset, p.tensors[i].offset + p.tensors[i].nbytes, spans[i]) for i in spans]
            for n, (start, end, (first, last)) in enumerate(placed):
                self.assertLessEqual(end, p.arena_size)
                for other_start, other_end, (a, b) in placed[n + 1:]:
                    if first <= b and a <= last:
                        self.assertTrue(end <= other_start or other_end <= start, f"seed {seed}")

    def test_sharing_a_place(self) -> None:
        tensors = [Tensor(I8, (4,)), Tensor(I8, (2, 2))]
        p = assemble(tensors, [], [0], [1], aliases={1: 0})
        self.assertEqual((p.tensors[1].offset, p.arena_size), (p.tensors[0].offset, 4))
        with self.assertRaises(ValueError):
            assemble([Tensor(I8, (4,)), Tensor(I8, (5,))], [], [0], [1], aliases={1: 0})


class File(unittest.TestCase):
    def test_there_and_back(self) -> None:
        programs = [case.program for case in all_cases()] + [Generator(s).program() for s in range(100)]
        for program in programs:
            self.assertEqual(from_bytes(program.to_bytes()), program)

    def test_layout(self) -> None:
        data = counter().to_bytes()
        magic, tensors, ops, arena, state, start, size, crc, ins, outs, zero = struct.unpack_from("<4sHHIIIIIBBH", data)
        self.assertEqual((magic, tensors, ops, arena, state, ins, outs, zero), (b"WGL1", 3, 2, 4, 2, 1, 1, 0))
        self.assertEqual((start, size), (32 + 4 + 3 * 20 + 2 * 24, 0))
        self.assertEqual(crc, zlib.crc32(data[32:]))

    def test_save_and_load(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "counter.wgl"
            counter().save(path)
            self.assertEqual(load(path), counter())

    def assert_refused(self, data: bytes, reason: Reason) -> None:
        with self.assertRaises(FormatError) as caught:
            from_bytes(data)
        self.assertEqual(caught.exception.reason, reason)

    def test_reasons(self) -> None:
        data = counter().to_bytes()
        self.assert_refused(data[:10], Reason.SIZE)
        self.assert_refused(data + b"\0", Reason.SIZE)
        self.assert_refused(b"WGL2" + data[4:], Reason.MAGIC)
        self.assert_refused(data[:-1] + bytes([data[-1] ^ 1]), Reason.CRC)
        self.assert_refused(data[:30] + b"\1\0" + data[32:], Reason.HEADER)

    def test_broken_programs_are_not_written(self) -> None:
        good = counter()
        add, copy = good.ops
        t = good.tensors
        broken = {
            Reason.TENSOR: replace(good, arena_size=1),
            Reason.IO: replace(good, inputs=(1,)),
            Reason.OPERATION: replace(good, ops=(replace(add, shift=31), copy)),
            Reason.SHAPE: replace(good, tensors=(replace(t[0], shape=(1,)),) + t[1:]),
            Reason.OVERLAP: replace(good, tensors=t[:2] + (replace(t[2], offset=1),), arena_size=4,
                                    ops=(replace(add, inputs=(0, 0)), copy)),
        }
        for reason, program in broken.items():
            with self.subTest(reason.name):
                with self.assertRaises(FormatError):
                    program.to_bytes()
                self.assert_refused(encode(program), reason)

    def test_in_place(self) -> None:
        tensors = [Tensor(I8, (4,)), Tensor(I8, (4,)), Tensor(I8, (256,), Kind.WEIGHTS)]
        op = Operation(Op.LUT, (0, 2), 1)
        validate(assemble(tensors, [op], [0], [1], {2: np.zeros(256)}, aliases={1: 0}))
        wide = [Tensor(I8, (4,)), Tensor(I16, (4,))]
        grown = assemble(wide, [Operation(Op.REQUANT, (0,), 1, flags=2, mult=1, shift=1)], [0], [1])
        low = tuple(replace(t, offset=0) for t in grown.tensors)
        overlapping = replace(grown, tensors=low)
        with self.assertRaisesRegex(FormatError, "OVERLAP"):
            validate(overlapping)


if __name__ == "__main__":
    unittest.main()
