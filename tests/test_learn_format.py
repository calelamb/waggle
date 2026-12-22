"""The learn records of a .wgl file (DESIGN.md, section 11): writer, reader, and every refusal in C and Python."""

import struct
import sys
import unittest
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from learncases import refused_files, two_layers  # noqa: E402
from randprog import LearnableGenerator  # noqa: E402
from runtime import host  # noqa: E402
from waggle.export.checks import FormatError, Reason  # noqa: E402
from waggle.export.fileformat import encode, from_bytes  # noqa: E402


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


class Format(unittest.TestCase):
    def test_there_and_back(self) -> None:
        program = two_layers()
        data = program.to_bytes()
        self.assertEqual(data[30:32], b"\x02\x00")
        self.assertEqual(from_bytes(data), program)
        self.assertEqual(c_reason(data), 0)
        for seed in range(100):
            made = LearnableGenerator(seed).learnable()
            self.assertEqual(from_bytes(made.to_bytes()), made)

    def test_a_record_is_12_bytes_before_the_weights(self) -> None:
        program = two_layers()
        data = program.to_bytes()
        start = struct.unpack_from("<I", data, 16)[0]
        self.assertEqual(struct.unpack_from("<HHBBBBBBH", data, start - 12), (1, 7, 90, 8, 90, 6, 40, 8, 0))

    def test_every_field_is_checked(self) -> None:
        for name, program in refused_files().items():
            with self.subTest(name):
                data = encode(program)
                self.assertEqual((c_reason(data), python_reason(data)), (Reason.LEARN, Reason.LEARN))

    def test_header_bytes(self) -> None:
        data = two_layers().to_bytes()
        for at, value in ((30, 1), (30, 3), (31, 1)):
            bad = data[:at] + bytes([value]) + data[at + 1:]
            self.assertEqual((c_reason(bad), python_reason(bad)), (Reason.HEADER, Reason.HEADER))

    def test_damaged_records_and_headers(self) -> None:
        """Random bytes in the learn records, with a right CRC: C and Python give the same reason."""
        data = two_layers().to_bytes()
        end = struct.unpack_from("<I", data, 16)[0]
        rng = np.random.default_rng(3)
        seen = set()
        for _ in range(3000):
            bad = bytearray(data)
            for _ in range(int(rng.integers(1, 3))):
                bad[int(rng.integers(end - 24, end))] = int(rng.choice([0, 1, 2, 7, 8, 255, int(rng.integers(256))]))
            bad[24:28] = struct.pack("<I", zlib.crc32(bytes(bad[32:])))
            reasons = (c_reason(bytes(bad)), python_reason(bytes(bad)))
            self.assertEqual(*reasons, bytes(bad[end - 24:end]).hex())
            seen.add(reasons[0])
        self.assertEqual(seen, {0, Reason.LEARN})


if __name__ == "__main__":
    unittest.main()
