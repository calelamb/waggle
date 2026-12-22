"""Receipts (DESIGN.md, section 13): C and Python make the same one after every step, also over a resume, and
`verify` says whether a log is what a device learned from.

A larger run: python tests/test_receipts.py --programs 2000 --steps 20
"""

import argparse
import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from learncases import two_layers  # noqa: E402
from randprog import LearnableGenerator  # noqa: E402
from runtime import host  # noqa: E402
from test_learn import Pair, classes  # noqa: E402
from waggle import interp, learn  # noqa: E402
from waggle.export.checks import FormatError  # noqa: E402
from waggle.export.graph import DType, pack  # noqa: E402
from waggle.export.learnblock import block_size, layout  # noqa: E402

SETTINGS = {"programs": 200, "steps": 20, "seed": 0}



class Crc(unittest.TestCase):
    def test_the_c_crc_is_zlibs(self) -> None:
        """The runtime's CRC-32, in pieces and whole, against zlib, for lengths 0 to 70,000."""
        import ctypes
        lib = host._library()[0]
        lib.wgl_crc32_update.restype = ctypes.c_uint32
        lib.wgl_crc32_update.argtypes = [ctypes.c_uint32, ctypes.c_char_p, ctypes.c_uint32]
        rng = np.random.default_rng(7)
        for n in [0, 1, 2, 3, 4, 5, 255, 256, 257, 4096, 70_000, *rng.integers(0, 5000, 40)]:
            data = rng.integers(0, 256, int(n), dtype=np.uint8).tobytes()
            cut = int(rng.integers(0, len(data) + 1))
            prev = int(rng.integers(0, 1 << 32))
            whole = lib.wgl_crc32_update(prev, data, len(data))
            pieces = lib.wgl_crc32_update(lib.wgl_crc32_update(prev, data[:cut], cut), data[cut:], len(data) - cut)
            self.assertEqual((whole, pieces), (zlib.crc32(data, prev),) * 2, n)

class Receipts(unittest.TestCase):
    def one(self, seed: int) -> int:
        """Steps on one random program, with a resume in a new pair half way."""
        generator = LearnableGenerator(seed)
        program = generator.learnable()
        pair, rng = Pair(program), np.random.default_rng(seed)
        pair.model.learn_start()
        pair.twin.learn_start()
        first = program.ops[layout(program)[0].op].inputs[0]
        expected = 0
        for step in range(SETTINGS["steps"]):
            where = f"seed {seed}, step {step}"
            if step == SETTINGS["steps"] // 2:    # state starts again in both
                block, pair = pair.twin.learn_block(), Pair(program)
                pair.model.learn_resume(block)
                pair.twin.learn_resume(block)
                self.assertEqual(pair.twin.receipt, expected, where)
            pair.run(self, generator.inputs_for(program), where)
            target = int(rng.integers(min(classes(program), 256)))
            x = pair.twin.tensor_bytes(first)
            expected = zlib.crc32(struct.pack("<I", expected) + x + bytes([target]))
            pair.learn(self, target, where)
            self.assertEqual((pair.model.receipt, pair.twin.receipt), (expected, expected), where)
        return SETTINGS["steps"]

    def test_c_and_python_after_every_step(self) -> None:
        steps = sum(self.one(seed) for seed in range(SETTINGS["seed"], SETTINGS["seed"] + SETTINGS["programs"]))
        if SETTINGS["programs"] != 200:
            print(f"\nreceipts: {SETTINGS['programs']} programs x {SETTINGS['steps']} steps = {steps} equal")

    def test_the_header_is_twelve_bytes(self) -> None:
        program = two_layers()
        model = host.Model(program.to_bytes())
        model.learn_start()
        self.assertEqual(model.learn_block()[:12], bytes(12))
        self.assertEqual(model.receipt, 0)
        self.assertEqual(layout(program)[0].w_at, 12)
        self.assertEqual(model._learn_size(), block_size(program))

    def test_crc_runs_backwards(self) -> None:
        rng = np.random.default_rng(0)
        for _ in range(500):
            receipt, tail = int(rng.integers(2**32)), rng.bytes(int(rng.integers(1, 40)))
            self.assertEqual(learn.previous_receipt(learn.next_receipt(receipt, tail), tail), receipt)


class Verify(unittest.TestCase):
    N = 40

    def setUp(self) -> None:
        self.program = two_layers()
        rng = np.random.default_rng(3)
        self.inputs = [rng.integers(-127, 128, size=4) for _ in range(self.N)]
        self.targets = [int(t) for t in rng.integers(0, 2, size=self.N)]
        model = host.Model(self.program.to_bytes())    # the "device" is the C runtime
        model.learn_start()
        for x, target in zip(self.inputs, self.targets):
            model.run(pack(x, DType.I8))
            model.learn(target)
        self.block = model.learn_block()

    def verdict(self, inputs: list, targets: list) -> learn.Verdict:
        return learn.verify(self.program, self.block, inputs, targets)

    def test_the_true_log(self) -> None:
        self.assertEqual(self.verdict(self.inputs, self.targets), learn.Verdict(True, self.N, None))

    def test_a_changed_target_is_found(self) -> None:
        for at in (0, 1, 17, self.N - 2, self.N - 1):
            targets = list(self.targets)
            targets[at] ^= 1
            self.assertEqual(self.verdict(self.inputs, targets), learn.Verdict(False, self.N, at))

    def test_a_changed_input_byte_is_found(self) -> None:
        for at, byte in ((0, 0), (9, 3), (self.N - 1, 2)):
            inputs = [x.copy() for x in self.inputs]
            inputs[at][byte] = 5 if inputs[at][byte] != 5 else 6
            self.assertEqual(self.verdict(inputs, self.targets), learn.Verdict(False, self.N, at))

    def test_a_longer_log_parts_where_the_device_stopped(self) -> None:
        more = self.verdict(self.inputs + [self.inputs[0]], self.targets + [0])
        self.assertEqual((more.same, more.first_difference), (False, self.N))

    def test_when_it_can_not_tell(self) -> None:
        shorter = self.verdict(self.inputs[:-1], self.targets[:-1])
        targets = list(self.targets)
        targets[3], targets[20] = 1 - targets[3], 1 - targets[20]
        for verdict in (shorter, self.verdict(self.inputs, targets)):
            self.assertEqual((verdict.same, verdict.first_difference), (False, None))

    def test_a_changed_block(self) -> None:
        at = layout(self.program)[0].g_at    # scratch: the block stays acceptable
        changed = self.block[:at] + bytes([self.block[at] ^ 1]) + self.block[at + 1:]
        verdict = learn.verify(self.program, changed, self.inputs, self.targets)
        self.assertEqual((verdict.same, verdict.first_difference), (False, None))

    def test_what_is_refused(self) -> None:
        with self.assertRaises(FormatError):
            learn.verify(self.program, self.block[:-1], self.inputs, self.targets)
        with self.assertRaisesRegex(ValueError, "targets"):
            self.verdict(self.inputs, self.targets[:-1])

    def test_a_log_saved_and_loaded(self) -> None:
        log = learn.Log()
        for x, target in zip(self.inputs, self.targets):
            log.add(x, target)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "log.npz"
            log.save(path)
            found = learn.Log.load(path)
            self.assertTrue(self.verdict(found.inputs, found.targets).same)
            np.savez(path, other=np.zeros(1))
            with self.assertRaisesRegex(ValueError, "inputs"):
                learn.Log.load(path)
        with self.assertRaisesRegex(ValueError, "empty"):
            learn.Log().save("unused.npz")
        with self.assertRaisesRegex(ValueError, "target"):
            learn.Log([np.zeros(4)], [])

    def test_fractions_are_quantized_like_run(self) -> None:
        twin = interp.Interpreter(self.program)
        scale = self.program.tensors[0].scale
        twin.learn_start()
        twin.run(np.array([0.5, -1.0, 0.25, 3.0]) * scale * 10)
        twin.learn(1)
        verdict = learn.verify(self.program, twin.learn_block(), [np.array([5, -10, 2, 30])], [1])
        self.assertTrue(verdict.same)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name, value in SETTINGS.items():
        parser.add_argument(f"--{name}", type=int, default=value)
    chosen, rest = parser.parse_known_args()
    SETTINGS.update(vars(chosen))
    unittest.main(argv=sys.argv[:1] + rest)
