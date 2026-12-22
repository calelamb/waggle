"""The eZ80 assembly kernels (runtime/ez80) called directly on the emulator, against a model of them in Python.

The portable C kernels are run over the same cases, so the model is checked against them too.
A larger run: python tests/test_ez80_kernels.py --cases 200000 [--seed 0] [--workers 8]
Needs WAGGLE_CEDEV and WAGGLE_CEMU; skipped without them.
"""

import argparse
import struct
import sys
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from waggle.targets import ti84ce  # noqa: E402
from waggle.targets._ti84ce_jobs import execute_raw  # noqa: E402

SETTINGS = {"cases": 6000, "seed": 0, "workers": 4}
# The kinds of targets/ti84ce/harness/kernels_main.c
DOT_I8, DOT_I4, DOT_T2, DOT_STEP, REQUANT, REQUANT_ROW = range(6)
PER_BYTE = {DOT_I8: 1, DOT_I4: 2, DOT_T2: 4}
# wtype of dot_step and in_type of requant_row (runtime/kernels.h)
I8, I16, I4, T2 = 0, 1, 4, 5
WEIGHT_KIND = {I8: DOT_I8, I4: DOT_I4, T2: DOT_T2}
SUM_LIMIT = (1 << 22) - 1
BATCH_BYTES = 0xC000      # results of one emulator run (the harness has 0xDFD8)
FLASH_ROOM = 0x200000     # cases of one emulator run
SCALE = struct.Struct("<hhBBB")


@dataclass
class Case:
    kind: int
    x: bytes = b""
    w: bytes = b""
    n: int = 0
    first: int = 0        # REQUANT: the sum
    step: int = 1
    type: int = 0
    scale: tuple = (-128, 127, 1, 1, 0)    # low, high, mult, shift, wide

    def pack(self) -> bytes:
        head = bytes([self.kind, self.type])
        numbers = (self.step, self.first, self.n, len(self.x), len(self.w))
        head += b"".join((v & 0xFFFFFF).to_bytes(3, "little") for v in numbers)
        return head + SCALE.pack(*self.scale) + self.x + self.w

    def result_bytes(self) -> int:
        return self.n * (2 if self.scale[4] else 1) if self.kind == REQUANT_ROW else 3


def weights(data: bytes, kind: int, first: int, n: int) -> np.ndarray:
    """Weights number first to first + n - 1 of a row, decoded the way runtime/kernels.c decodes them."""
    raw = np.frombuffer(data, np.uint8).astype(np.int64)
    at = np.arange(first, first + n)
    if kind == DOT_I8:
        return ((raw[at] ^ 0x80) - 0x80)
    if kind == DOT_I4:
        return (((raw[at // 2] >> (4 * (at % 2))) & 15) ^ 8) - 8
    return (((raw[at // 4] >> (2 * (at % 4))) & 3) ^ 2) - 2


def requant(a: int, scale: tuple) -> int:
    low, high, mult, shift, _ = scale
    a = max(-SUM_LIMIT, min(SUM_LIMIT, a))
    v = (a * mult + (1 << (shift - 1))) >> shift
    return low if v < low else high if v > high else v


def expected(case: Case) -> bytes:
    """The bytes the harness has to leave for this case."""
    if case.kind == REQUANT:
        return (requant(case.first, case.scale) & 0xFFFFFF).to_bytes(3, "little")
    if case.kind == REQUANT_ROW:
        values = np.frombuffer(case.x, "<i2" if case.type == I16 else "i1")
        size = 2 if case.scale[4] else 1
        return b"".join((requant(int(v), case.scale) & (256 ** size - 1)).to_bytes(size, "little") for v in values)
    x = np.frombuffer(case.x, np.int8).astype(np.int64)
    if case.kind == DOT_STEP:
        x, kind = x[::case.step][:case.n], WEIGHT_KIND[case.type]
    else:
        kind = case.kind
    total = int(x[:case.n] @ weights(case.w, kind, case.first, case.n))
    return (total & 0xFFFFFF).to_bytes(3, "little")     # sums wrap at 24 bits, like int24_t


def _size(rng: np.random.Generator) -> int:
    pick = rng.random()
    if pick < 0.35:
        return int(rng.integers(0, 10))
    if pick < 0.93:
        return int(rng.integers(0, 80))
    if pick < 0.985:
        return int(rng.integers(80, 700))
    # around the places where the 16-bit block counter of the loops carries
    return int(rng.choice([1020, 1023, 1024, 1025, 1027, 1028, 2048, 2051, 3075]))


def _bytes(rng: np.random.Generator, n: int) -> bytes:
    """Bytes with the awkward values common: 0, 1, -1, 127, -128."""
    data = rng.integers(0, 256, size=n)
    special = rng.choice([0x00, 0x01, 0xFF, 0x7F, 0x80], size=n)
    share = rng.choice([0.0, 0.3, 1.0], p=[0.3, 0.55, 0.15])
    return np.where(rng.random(n) < share, special, data).astype(np.uint8).tobytes()


def dot_case(rng: np.random.Generator, kind: int) -> Case:
    n = _size(rng)
    first = int(rng.integers(0, 13)) if rng.random() < 0.9 else int(rng.integers(0, 3000))
    per = PER_BYTE[kind]
    return Case(kind, x=_bytes(rng, n), w=_bytes(rng, (first + n + per - 1) // per), n=n, first=first)


def step_case(rng: np.random.Generator, kind: int) -> Case:
    wtype = int(rng.choice([I8, I4, T2]))
    n, first = _size(rng), int(rng.integers(0, 13))
    step = int(rng.choice([1, 2, 3, 8, 17, 64]))
    if n * step > 40000:
        step = 1
    per = PER_BYTE[WEIGHT_KIND[wtype]]
    return Case(kind, x=_bytes(rng, max(0, (n - 1) * step + 1) if n else 0), w=_bytes(rng, (first + n + per - 1) // per),
                n=n, first=first, step=step, type=wtype)


def _sum(rng: np.random.Generator) -> int:
    """A 24-bit sum: small, near the 22-bit limit, or anything."""
    pick = rng.random()
    if pick < 0.4:
        return int(rng.integers(-3000, 3000))
    if pick < 0.6:
        return int(rng.choice([SUM_LIMIT, -SUM_LIMIT]) + rng.integers(-3, 4))
    if pick < 0.65:
        return int(rng.choice([-(1 << 23), (1 << 23) - 1, 0]))
    return int(rng.integers(-(1 << 23), 1 << 23))


def _scale(rng: np.random.Generator, wide: int) -> tuple:
    """Mostly what the runtime builds (runtime/ops.c), sometimes any 16-bit limits."""
    top = 32767 if wide else 127
    low, high = (0 if rng.random() < 0.3 else -top), top
    if rng.random() < 0.1:
        low, high = sorted(int(v) for v in rng.integers(-32768, 32768, size=2))
    mult = int(rng.choice([1, 255])) if rng.random() < 0.1 else int(rng.integers(1, 256))
    shift = int(rng.integers(1, 16)) if rng.random() < 0.8 else int(rng.integers(16, 31))
    return low, high, mult, shift, wide


def requant_case(rng: np.random.Generator, kind: int) -> Case:
    wide = int(rng.random() < 0.4)
    scale = _scale(rng, wide)
    if kind == REQUANT:
        a = _sum(rng)
        if rng.random() < 0.4:      # aim at the rounding steps: odd halves of 2^shift
            step = (1 << scale[3]) // 2
            a = max(-(1 << 23), min((1 << 23) - 1, (int(rng.integers(-300, 300)) * step) // scale[2]))
        return Case(kind, first=a, scale=scale)
    n, in_type = min(_size(rng), 1500), int(rng.choice([I8, I16]))
    return Case(kind, x=_bytes(rng, n * (2 if in_type == I16 else 1)), n=n, type=in_type, scale=scale)


def make_cases(seed: int, count: int, kinds: tuple) -> list[Case]:
    rng = np.random.default_rng(seed)
    makers = {DOT_I8: dot_case, DOT_I4: dot_case, DOT_T2: dot_case, DOT_STEP: step_case,
              REQUANT: requant_case, REQUANT_ROW: requant_case}
    return [makers[kind](rng, kind) for kind in rng.choice(kinds, size=count).tolist()]


def batches(cases: list[Case]) -> list[list[Case]]:
    out, results, flash = [[]], 0, 0
    for case in cases:
        r, f = case.result_bytes(), 32 + len(case.x) + len(case.w)
        if results + r > BATCH_BYTES or flash + f > FLASH_ROOM:
            out.append([])
            results, flash = 0, 0
        out[-1].append(case)
        results, flash = results + r, flash + f
    return [group for group in out if group]


def wrong_cases(cases: list[Case], kernels: str, workers: int = 4) -> list[str]:
    """One line for every case on which this build of the kernels does not give what the model gives."""
    built = ti84ce.build(kernels, "kernels_main.c")
    groups = batches(cases)

    def one(group: list[Case]) -> list[str]:
        data, _ = execute_raw(built, struct.pack("<I", len(group)) + b"".join(c.pack() for c in group))
        at, found = 0, []
        for case in group:
            want = expected(case)
            got = data[at:at + len(want)]
            at += len(want)
            if got != want:
                found.append(f"kind {case.kind} type {case.type} n {case.n} first {case.first} step {case.step} "
                             f"scale {case.scale}: {got[:24].hex()} instead of {want[:24].hex()}")
        return found

    with ThreadPoolExecutor(workers) as pool:
        return [line for found in pool.map(one, groups) for line in found]


@unittest.skipUnless(ti84ce.available(), f"no eZ80: {ti84ce.missing()}")
class Kernels(unittest.TestCase):
    def check(self, kinds: tuple) -> None:
        start = time.time()
        cases = make_cases(SETTINGS["seed"], SETTINGS["cases"], kinds)
        for kernels in ("asm", "c"):
            self.assertEqual(wrong_cases(cases, kernels, SETTINGS["workers"])[:10], [], kernels)
        print(f"\neZ80 kernels {kinds}: {len(cases)} cases, {time.time() - start:.0f} s", file=sys.stderr)

    def test_dot_products(self) -> None:
        self.check((DOT_I8, DOT_I4, DOT_T2))

    def test_stepped_dot_products(self) -> None:
        self.check((DOT_STEP,))

    def test_requant(self) -> None:
        self.check((REQUANT, REQUANT_ROW))

    def test_requant_at_its_edges(self) -> None:
        """Every shift, the ends of the 22-bit range and the halves that decide the rounding."""
        cases = []
        for shift in range(1, 31):
            for mult in (1, 3, 128, 255):
                for a in (0, 1, -1, SUM_LIMIT, SUM_LIMIT + 1, -SUM_LIMIT, -SUM_LIMIT - 1, -SUM_LIMIT - 2,
                          (1 << 23) - 1, -(1 << 23), 1 << min(shift - 1, 22), -(1 << min(shift - 1, 22))):
                    cases.append(Case(REQUANT, first=a, scale=(-32767, 32767, mult, shift, 1)))
        for kernels in ("asm", "c"):
            self.assertEqual(wrong_cases(cases, kernels)[:10], [], kernels)

    def test_every_start_and_length(self) -> None:
        """Each place of `first` in its byte with every short length, for each weight type."""
        rng = np.random.default_rng(1)
        cases = []
        for kind, per in PER_BYTE.items():
            for first in range(9):
                for n in range(18):
                    w = _bytes(rng, (first + n + per - 1) // per)
                    cases.append(Case(kind, x=_bytes(rng, n), w=w, n=n, first=first))
            for code in range(256):    # every byte of weights against the two ends of an activation
                for x in (b"\x80", b"\x7f"):
                    cases.append(Case(kind, x=x * per, w=bytes([code]), n=per))
        for kernels in ("asm", "c"):
            self.assertEqual(wrong_cases(cases, kernels)[:10], [], kernels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name, value in SETTINGS.items():
        parser.add_argument(f"--{name}", type=int, default=value)
    chosen, rest = parser.parse_known_args()
    SETTINGS.update(vars(chosen))
    unittest.main(argv=sys.argv[:1] + rest)
