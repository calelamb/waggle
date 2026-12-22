"""Thousands of damaged files, in C built with sanitizers and run between guard pages (see damage_driver.c).

UndefinedBehaviorSanitizer is always on. AddressSanitizer is added where it works: with some versions of
Apple's clang and macOS it hangs even on an empty program, so it is tried on one first.
"""

import struct
import subprocess
import tempfile
import unittest
import zlib
from pathlib import Path

import numpy as np

from opcases import all_cases, counter
from randprog import Generator, LearnableGenerator
from runtime import host
from waggle.export.checks import FormatError
from waggle.export.fileformat import from_bytes

DRIVER = Path(__file__).with_name("damage_driver.c")
SANITIZE = ("-g", "-O1", "-fsanitize=undefined", "-fno-sanitize-recover=all")
VALUES = (0, 1, 2, 3, 4, 5, 127, 128, 255, 256, 32767, 32768, 65534, 65535, 1 << 23, 0xFFFFFF, 0x7FFFFFFF,
          0xFFFFFFF0, 0xFFFFFFFF)


def fix_crc(data: bytearray) -> bytes:
    """Without this the CRC would turn every damaged file away before the other checks see it."""
    if len(data) >= 32:
        data[24:28] = struct.pack("<I", zlib.crc32(bytes(data[32:])))
    return bytes(data)


def damage(data: bytes, rng: np.random.Generator) -> bytes:
    out = bytearray(data)
    tables = struct.unpack_from("<I", data, 16)[0]
    how = int(rng.integers(8))
    if how == 0:      # cut off, sometimes with a header that agrees
        out = out[:int(rng.integers(len(out)))]
        if len(out) >= tables and rng.random() < 0.8:
            out[20:24] = struct.pack("<I", len(out) - tables)
    elif how == 1:    # longer
        out += bytes(rng.integers(0, 256, size=int(rng.integers(1, 40)), dtype=np.uint8))
        if rng.random() < 0.8:
            out[20:24] = struct.pack("<I", len(out) - tables)
    elif how < 5:     # a few bytes anywhere in the header and tables
        for _ in range(int(rng.integers(1, 4))):
            out[int(rng.integers(4, tables))] = int(rng.choice([0, 1, 2, 3, 4, 17, 255, int(rng.integers(256))]))
    elif how < 7:     # a whole field gets an extreme value
        width = int(rng.choice([1, 2, 4]))
        at = int(rng.integers(4, tables - width + 1))
        value = int(rng.choice(VALUES)) & ((1 << (8 * width)) - 1)
        out[at:at + width] = value.to_bytes(width, "little")
    else:             # anywhere, the weights included
        for _ in range(int(rng.integers(1, 9))):
            out[int(rng.integers(len(out)))] ^= int(rng.integers(1, 256))
    return bytes(out) if rng.random() < 0.05 else fix_crc(out)


def reason_in_python(data: bytes) -> int:
    try:
        from_bytes(data)
    except FormatError as error:
        return int(error.reason)
    return 0


def address_sanitizer_works(folder: Path) -> bool:
    source = folder / "empty.c"
    source.write_text("int main(void) { return 0; }\n")
    try:
        program = host.compile_c([source], folder / "empty", ("-fsanitize=address",))
        return subprocess.run([str(program)], capture_output=True, timeout=5).returncode == 0
    except (RuntimeError, subprocess.TimeoutExpired):
        return False


class Damage(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.folder = tempfile.TemporaryDirectory(prefix="waggle-damage-")
        sources = [DRIVER, *host.SOURCES]
        asan = address_sanitizer_works(Path(cls.folder.name))
        flags = SANITIZE + (("-fsanitize=address",) if asan else ())
        cls.driver = host.compile_c(sources, Path(cls.folder.name) / "driver", flags)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.folder.cleanup()

    def drive(self, files: list[bytes]) -> list[tuple[int, int]]:
        pack = Path(self.folder.name) / "pack"
        pack.write_bytes(b"".join(struct.pack("<I", len(f)) + f for f in files))
        done = subprocess.run([str(self.driver), str(pack)], capture_output=True, text=True, timeout=80)
        self.assertEqual((done.returncode, done.stderr[-4000:]), (0, ""),
                         f"after {len(done.stdout.splitlines())} files")
        lines = [tuple(int(n) for n in line.split()) for line in done.stdout.splitlines()]
        self.assertEqual(len(lines), len(files))
        return lines

    def test_the_guard_catches_one_byte_too_far(self) -> None:
        done = subprocess.run([str(self.driver), "selftest"], capture_output=True, timeout=30)
        self.assertNotEqual(done.returncode, 0)

    def test_whole_files_run(self) -> None:
        files = [c.program.to_bytes() for c in all_cases()]
        files += [Generator(seed).program().to_bytes() for seed in range(500)]
        files += [LearnableGenerator(seed).learnable().to_bytes() for seed in range(200)]
        for opened, ran in self.drive(files):
            self.assertEqual(opened, 0)
            self.assertIn(ran, (0, 10))

    def test_damaged_files(self) -> None:
        rng = np.random.default_rng(2)
        originals = [c.program.to_bytes() for c in all_cases()] + [counter().to_bytes()]
        originals += [Generator(seed).program().to_bytes() for seed in range(200)]
        originals += [LearnableGenerator(seed).learnable().to_bytes() for seed in range(100)]
        files = [damage(originals[i % len(originals)], rng) for i in range(12000)]
        results = self.drive(files)
        differ = [(i, c, p) for i, ((c, _), p) in enumerate(zip(results, map(reason_in_python, files))) if c != p]
        self.assertEqual(differ, [], "(file, reason in C, reason in Python)")
        accepted = sum(opened == 0 for opened, _ in results)
        # both sides of the checks have to be exercised, or the test says little
        self.assertGreater(accepted, 500)
        self.assertGreater(len(files) - accepted, 3000)
        self.assertGreaterEqual(len({opened for opened, _ in results}), 8)

    def test_every_truncation(self) -> None:
        data = Generator(7).program().to_bytes()
        files = [data[:n] for n in range(0, len(data), max(1, len(data) // 2000))]
        self.assertTrue(all(opened != 0 for opened, _ in self.drive(files)))


if __name__ == "__main__":
    unittest.main()
