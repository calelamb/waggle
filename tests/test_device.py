"""waggle.device: the report, and its numbers against runs on the emulated eZ80."""

import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "targets" / "ti84ce")]

from opcases import counter  # noqa: E402
from randprog import Generator  # noqa: E402
from shapes import KINDS, sample  # noqa: E402
from waggle import device  # noqa: E402
from waggle.export.graph import DType, Kind, Op, Operation, Program, Tensor, assemble  # noqa: E402
from waggle.targets import ti84ce  # noqa: E402


def stacked(seed: int = 0) -> Program:
    """A small convolution network built by hand: conv, pool, linear, linear."""
    rng = np.random.default_rng(seed)
    t = [Tensor(DType.I8, (12, 12, 1)), Tensor(DType.I8, (4, 3, 3, 1), Kind.WEIGHTS),
         Tensor(DType.I8, (12, 12, 4)), Tensor(DType.I8, (6, 6, 4)), Tensor(DType.I8, (144,)),
         Tensor(DType.I4, (24, 144), Kind.WEIGHTS), Tensor(DType.I8, (24,)),
         Tensor(DType.I8, (10, 24), Kind.WEIGHTS), Tensor(DType.I8, (10,))]
    values = {1: rng.integers(-20, 21, (4, 3, 3, 1)), 5: rng.integers(-7, 8, (24, 144)),
              7: rng.integers(-50, 51, (10, 24))}
    ops = [Operation(Op.CONV2D, (0, 1), 2, mult=200, shift=11, flags=1, params=(1, 1)),
           Operation(Op.MAXPOOL2D, (2,), 3, params=(2, 2)),
           Operation(Op.LINEAR, (4, 5), 6, mult=150, shift=12, flags=1),
           Operation(Op.LINEAR, (6, 7), 8, mult=150, shift=12)]
    return assemble(t, ops, [0], [8], values, aliases={4: 3})


class Reports(unittest.TestCase):
    def test_devices_and_unknown_names(self) -> None:
        self.assertIn("ti84ce", device.devices())
        with self.assertRaisesRegex(ValueError, "unknown device"):
            device.report(counter(), "abacus")
        with self.assertRaises(ValueError):
            device.report(counter(), extra_ram=-1)

    def test_rows_and_totals(self) -> None:
        program = stacked()
        r = device.report(program)
        self.assertEqual([row.op for row in r.rows], ["CONV2D", "MAXPOOL2D", "LINEAR", "LINEAR"])
        self.assertEqual([row.dtype for row in r.rows], ["I8", "I8", "I4", "I8"])
        self.assertEqual((r.rows[0].outputs, r.rows[2].terms), (576, 24 * 144))
        self.assertGreater(r.cycles, sum(row.cycles for row in r.rows))
        self.assertAlmostEqual(r.ms, r.cycles / 48_000, places=6)
        self.assertEqual((r.label, r.fits, r.reasons), ("measured", True, ()))
        self.assertEqual(r.ram_bytes, program.arena_size + program.state_size)
        for word in ("CONV2D", "cycles", "fits:    yes", "emulated"):
            self.assertIn(word, str(r))
        self.assertEqual(device.report(program.to_bytes()).cycles, r.cycles)

    def test_what_does_not_fit(self) -> None:
        r = device.report(counter(), extra_ram=100_000)
        self.assertFalse(r.fits)
        self.assertIn("RAM", r.reasons[0])
        rng = np.random.default_rng(0)
        big = assemble([Tensor(DType.I8, (400,)), Tensor(DType.I8, (200, 400), Kind.WEIGHTS),
                        Tensor(DType.I8, (200,))], [Operation(Op.LINEAR, (0, 1), 2, mult=1, shift=1)], [0], [2],
                       {1: rng.integers(-3, 4, (200, 400))})
        r = device.report(big)
        self.assertFalse(r.fits)
        self.assertIn("AppVar", r.reasons[0])
        self.assertIn("no: ", str(r))

    def test_window_counts(self) -> None:
        brute = lambda size, k, s, p, n: sum(0 <= i * s - p + d < size for i in range(n) for d in range(k))
        for size, k, s, p in [(5, 3, 1, 1), (4, 5, 2, 2), (7, 1, 3, 0), (3, 3, 1, 2)]:
            places = (size + 2 * p - k) // s + 1
            self.assertEqual(device._window(size, k, s, p, places), brute(size, k, s, p, places))

    def test_every_operation_has_measurements(self) -> None:
        table = device.load("ti84ce")
        have = {(row["op"], row["dtype"]) for row in table["op"]}
        self.assertLessEqual({(op.name, d) for op, d in KINDS}, have)
        for seed in range(100):
            r = device.report(Generator(seed).program())
            self.assertTrue(all(row.cycles > 0 for row in r.rows), seed)


def measured_and_reported(programs: list) -> list[float]:
    """The relative error of the report's total against one run on the eZ80, per program."""
    errors = []
    for program, inputs in programs:
        result = ti84ce.run(program.to_bytes(), inputs)
        assert result.error == 0
        errors.append(abs(device.report(program).cycles - result.cycles) / result.cycles)
    return errors


@unittest.skipUnless(ti84ce.available(), f"no eZ80: {ti84ce.missing()}")
class AgainstTheEz80(unittest.TestCase):
    def test_whole_models(self) -> None:
        program = stacked()
        errors = measured_and_reported([(program, [bytes(144)])])
        self.assertLess(errors[0], 0.10)

    def test_single_operations_not_used_for_the_fit(self) -> None:
        rng = np.random.default_rng(12345)
        jobs, programs = [], []
        for op, dtype in KINDS:
            program, inputs = sample(op, dtype, rng)
            programs.append(program)
            jobs.append(ti84ce.Job(program.to_bytes(), (inputs,), ti84ce.PROFILE))
        answers, _ = ti84ce.execute(ti84ce.build(), jobs)
        errors = [abs(device.report(p).cycles - a.calls[0].steps[0]) / a.calls[0].steps[0]
                  for p, a in zip(programs, answers)]
        print(f"\nheld-out single operations: mean {np.mean(errors):.1%}, worst {max(errors):.1%}", file=sys.stderr)
        self.assertLess(float(np.mean(errors)), 0.08)

    def test_the_timer_and_the_emulator_count_alike(self) -> None:
        model = stacked().to_bytes()
        job = lambda repeat: ti84ce.Job(model, (bytes(144),), 0, repeat)
        totals, timers = [], []
        for repeat in (2, 6):
            answers, info = ti84ce.execute(ti84ce.build(), [job(repeat)])
            totals.append(info["stats"]["cycles"] - info["stats"]["halted"])
            timers.append(answers[0].calls[0].cycles)
        by_stats, by_timer = totals[1] - totals[0], timers[1] - timers[0]
        self.assertLess(abs(by_stats - by_timer) / by_stats, 0.01)


if __name__ == "__main__":
    unittest.main()
