"""The AppVar writer (waggle/export/ti.py), the demo's reader of datasets, and the calculator program's build."""

import ctypes
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT)]

from runtime import host  # noqa: E402
from waggle.export.graph import DType, Op, pack  # noqa: E402
from waggle.export.ti import MOST, pack_dataset, save_8xv, to_8xv  # noqa: E402
from waggle.targets._ti84ce_build import cedev  # noqa: E402

DEMO = ROOT / "targets" / "ti84ce" / "demo"
# Written by the Pico lab's tools/cable.py pack_file for the data below (everything behind its own comment).
DATA = b"WGL1\x00\x01\x02\xff"
GOLDEN = {True: "1b000d000a001557474c544553540000800a00080057474c31000102ff0505",
          False: "1b000d000a001557474c544553540000000a00080057474c31000102ff8504"}


def read_8xv(file: bytes) -> tuple[str, bool, bytes]:
    """A strict reader: (name, archived, data). Every length and the checksum have to agree."""
    assert file[:11] == b"**TI83F*\x1a\x0a\x00", "signature"
    length = struct.unpack_from("<H", file, 53)[0]
    entry = file[55:55 + length]
    assert len(file) == 55 + length + 2, "length"
    assert sum(entry) & 0xFFFF == struct.unpack_from("<H", file, 55 + length)[0], "checksum"
    head, size, kind, name, version, flag, again = struct.unpack_from("<HHB8sBBH", entry)
    assert (head, kind, version) == (13, 0x15, 0) and size == again == len(entry) - 17, "entry"
    assert struct.unpack_from("<H", entry, 17)[0] == size - 2, "data length"
    return name.rstrip(b"\0").decode(), flag == 0x80, entry[19:]


class AppVars(unittest.TestCase):
    def test_known_good_layout(self) -> None:
        for archived, expected in GOLDEN.items():
            self.assertEqual(to_8xv(DATA, "WGLTEST", archived)[53:].hex(), expected)

    def test_round_trip(self) -> None:
        rng = np.random.default_rng(0)
        for size in (0, 1, 2, 255, 256, 4000, MOST):
            data = rng.integers(0, 256, size=size, dtype=np.uint8).tobytes()
            self.assertEqual(read_8xv(to_8xv(data, "A1")), ("A1", True, data))
        self.assertEqual(read_8xv(to_8xv(b"x", "ABCDEFGH", archived=False)), ("ABCDEFGH", False, b"x"))

    def test_refusals(self) -> None:
        for name in ("", "ABCDEFGHI", "1AB", "lower", "A B", "Ä", "A\n"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                to_8xv(b"", name)
        with self.assertRaisesRegex(ValueError, "65,505"):
            to_8xv(bytes(MOST + 1), "BIG")

    def test_save_takes_a_program_or_bytes(self) -> None:
        from opcases import counter

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "m.8xv"
            for thing in (counter(), counter().to_bytes()):
                save_8xv(thing, path, "WGLMODEL")
                self.assertEqual(read_8xv(path.read_bytes())[2], counter().to_bytes())


class Datasets(unittest.TestCase):
    def test_layout(self) -> None:
        got = pack_dataset([np.array([1, -1]), b"\x05\x06"], [3, 200])
        self.assertEqual(got, b"WGD1\x02\x00\x02\x00" + b"\x01\xff\x03" + b"\x05\x06\xc8")

    def test_refusals(self) -> None:
        bad = [([], []), ([b"1"], []), ([b"1", b"12"], [0, 0]), ([b""], [0]), ([b"1"], [256]),
               ([np.array([0.5])], [0]), ([np.array([300])], [0]), ([bytes(1000)] * 70, [0] * 70)]
        for inputs, labels in bad:
            with self.subTest(labels=labels[:3]), self.assertRaises(ValueError):
                pack_dataset(inputs, labels)

    def test_the_demo_reads_what_python_writes(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = host.compile_c([DEMO / "src" / "dataset.c"], Path(folder) / "d.so", ("-shared", "-fPIC"))
            lib = ctypes.CDLL(str(path))

            class Set(ctypes.Structure):
                _fields_ = [("records", ctypes.c_void_p), ("count", ctypes.c_uint16), ("size", ctypes.c_uint16)]

            lib.wgd_open.restype = ctypes.c_bool
            lib.wgd_input.restype = ctypes.c_void_p
            lib.wgd_label.restype = lib.wgd_class.restype = ctypes.c_uint8
            inputs = [bytes([i, 255 - i, 7]) for i in range(20)]
            data, found = pack_dataset(inputs, list(range(20))), Set()
            buffer = ctypes.create_string_buffer(data, len(data))
            self.assertTrue(lib.wgd_open(ctypes.byref(found), buffer, ctypes.c_uint32(len(data))))
            self.assertEqual((found.count, found.size), (20, 3))
            for i, x in enumerate(inputs):
                self.assertEqual(ctypes.string_at(lib.wgd_input(ctypes.byref(found), i), 3), x)
                self.assertEqual(lib.wgd_label(ctypes.byref(found), i), i)
            for short in (len(data) - 1, 7, 0):
                self.assertFalse(lib.wgd_open(ctypes.byref(found), buffer, ctypes.c_uint32(short)))
            self.assertEqual(lib.wgd_class(bytes([9]), ctypes.c_uint32(1)), 9)
            self.assertEqual(lib.wgd_class(pack(np.array([-5, 40, 2]), DType.I8), ctypes.c_uint32(3)), 1)


@unittest.skipUnless(cedev() is not None and shutil.which("make"), "set WAGGLE_CEDEV to build the calculator program")
class CalculatorProgram(unittest.TestCase):
    def test_it_builds(self) -> None:
        with tempfile.TemporaryDirectory(prefix="waggle-demo-") as folder:
            copy = Path(folder)
            shutil.copytree(ROOT / "runtime", copy / "runtime")
            shutil.copytree(DEMO, copy / "targets" / "ti84ce" / "demo", ignore=shutil.ignore_patterns("obj", "bin"))
            demo = copy / "targets" / "ti84ce" / "demo"
            env = dict(os.environ, PATH=f"{cedev() / 'bin'}{os.pathsep}{os.environ['PATH']}")
            done = subprocess.run(["make"], cwd=demo, env=env, capture_output=True, text=True, timeout=300)
            self.assertEqual(done.returncode, 0, done.stdout[-3000:] + done.stderr[-3000:])
            self.assertTrue((demo / "bin" / "WGLDEMO.8xp").is_file())
            self.assertNotIn("warning: unused", done.stdout)
            from waggle.targets._ti84ce_build import _check_ix

            generated = list((demo / "obj").rglob("*.s"))
            self.assertTrue(generated)
            self.assertEqual([hit for path in generated for hit in _check_ix().suspects(path)], [])


if __name__ == "__main__":
    unittest.main()
