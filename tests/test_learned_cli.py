"""Reading a block back (DESIGN.md, section 13): from_8xv, and `waggle learned` on a model that learned digits."""

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runtime import host  # noqa: E402
from test_learn_export import ready, trained_on_digits  # noqa: E402
from waggle import data, interp, learn  # noqa: E402
from waggle.cli import main  # noqa: E402
from waggle.export import Learn, compile, pack, with_learned  # noqa: E402
from waggle.export.ti import from_8xv, to_8xv  # noqa: E402
from waggle.tensor import Tensor  # noqa: E402


class From8xv(unittest.TestCase):
    def test_round_trip(self) -> None:
        rng = np.random.default_rng(0)
        for size in (0, 1, 100, 65_505):
            payload = rng.bytes(size)
            self.assertEqual(from_8xv(to_8xv(payload, "WGLLEARN", archived=bool(size % 2))), ("WGLLEARN", payload))

    def test_what_is_refused(self) -> None:
        good = to_8xv(b"hello world", "A1")

        def poked(at: int, value: int, fix: bool = True) -> bytes:
            data = bytearray(good)
            data[at] = value
            if fix:
                data[-2:] = (sum(data[55:-2]) & 0xFFFF).to_bytes(2, "little")
            return bytes(data)

        cases = {"not an": b"WGL1" * 30, "checksum": poked(75, 0, fix=False), "length": good + b"\0",
                 "AppVar": poked(59, 0x05), "sizes": poked(72, 1)}
        for words, data in cases.items():
            with self.subTest(words), self.assertRaisesRegex(ValueError, words):
                from_8xv(data)


class Learned(unittest.TestCase):
    """The digits model learns 60 new digits in C; the command looks at what it learned."""

    @classmethod
    def setUpClass(cls) -> None:
        model, loader, sample = trained_on_digits()
        cls.program = compile(ready(model, loader), Tensor(sample[:1]), learn=Learn(["0", "2"], lr=0.05))
        new = data.digits(60, seed=5).arrays
        device = host.Model(cls.program.to_bytes())
        device.learn_start()
        inp = cls.program.tensors[cls.program.inputs[0]]
        for x, y in zip(*new):
            device.run(pack(interp.quantize_input(x, inp.dtype, inp.scale), inp.dtype))
            device.learn(int(y))
        cls.block, cls.log = device.learn_block(), learn.Log(*new)

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.model = self.folder / "digits.wgl"
        self.program.save(self.model)
        (self.folder / "LEARN.8xv").write_bytes(to_8xv(self.block, "WGLLEARN"))
        (self.folder / "block.bin").write_bytes(self.block)
        self.log.save(self.folder / "log.npz")

    def command(self, *args: str) -> tuple[int, str]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = main(["learned", str(self.model), *args])
        return code, out.getvalue()

    def test_an_appvar_and_raw_bytes_say_the_same(self) -> None:
        code, text = self.command(str(self.folder / "LEARN.8xv"))
        self.assertEqual((code, text), self.command(str(self.folder / "block.bin")))
        self.assertEqual(code, 0)
        twin = interp.Interpreter(self.program)
        twin.learn_resume(self.block)
        self.assertIn(f"steps 60, rows skipped {twin.skipped}, receipt {twin.receipt:08x}", text)
        self.assertEqual(text.count("differ from the file, mean |change|"), 2)

    def test_the_log_and_freezing(self) -> None:
        out = self.folder / "frozen.wgl"
        code, text = self.command(str(self.folder / "LEARN.8xv"), "--log", str(self.folder / "log.npz"),
                                  "--freeze", str(out))
        self.assertEqual(code, 0, text)
        self.assertIn("the same, byte for byte, after replaying 60 examples", text)
        self.assertEqual(out.read_bytes(), with_learned(self.program, self.block).to_bytes())

    def test_a_log_that_is_not_what_was_learned(self) -> None:
        changed = learn.Log(self.log.inputs, self.log.targets)
        changed.targets[11] = (changed.targets[11] + 1) % 10
        changed.save(self.folder / "other.npz")
        out = self.folder / "frozen.wgl"
        code, text = self.command(str(self.folder / "block.bin"), "--log", str(self.folder / "other.npz"),
                                  "--freeze", str(out))
        self.assertEqual(code, 1)
        self.assertIn("NOT the same after replaying 60 examples; they parted at example 11", text)
        self.assertFalse(out.exists())

    def test_what_is_refused(self) -> None:
        short = self.folder / "short.bin"
        short.write_bytes(self.block[:-1])
        code, text = self.command(str(short))
        self.assertEqual(code, 1)
        self.assertIn("refused, reason 13", text)
        damaged = self.folder / "damaged.8xv"
        data = bytearray((self.folder / "LEARN.8xv").read_bytes())
        data[100] ^= 1
        damaged.write_bytes(bytes(data))
        self.assertEqual(self.command(str(damaged))[0], 1)
        self.assertEqual(self.command(str(self.folder / "nothing"))[0], 2)
        code, text = self.command(str(self.folder / "block.bin"), "--log", str(self.folder / "nothing.npz"))
        self.assertEqual(code, 2, text)


if __name__ == "__main__":
    unittest.main()
