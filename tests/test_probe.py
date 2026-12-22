"""waggle.probe: the C project it writes, the log it reads and the device table that comes out."""
from __future__ import annotations

import contextlib
import io
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(ROOT / "targets" / "ti84ce")]

import waggle.cli  # noqa: E402
from waggle import device  # noqa: E402
from waggle.export.graph import DType, Kind, Op, Operation, Tensor, assemble  # noqa: E402
from waggle.probe import cli, fitting, make, read, shapes  # noqa: E402
from waggle.runtime import host  # noqa: E402

CC = shutil.which("cc")
SOURCES = ("probe_main.c", "probe_common.c", "probe_programs.c", "port_host.c")


def temporary(test: type | unittest.TestCase) -> Path:
    folder = tempfile.TemporaryDirectory()
    register = test.addClassCleanup if isinstance(test, type) else test.addCleanup
    register(folder.cleanup)
    return Path(folder.name)


def build_and_run(folder: Path) -> str:
    """The command of the project's README, with the strict flags."""
    sources = [folder / name for name in SOURCES] + sorted((folder / "runtime").glob("*.c"))
    command = ["cc", *host.FLAGS, "-O2", f"-I{folder}", f"-I{folder / 'runtime'}", "-o", str(folder / "probe")]
    built = subprocess.run([*command, *map(str, sources)], capture_output=True, text=True, timeout=100)
    if built.returncode != 0:
        raise AssertionError(f"cc failed:\n{built.stderr[-4000:]}")
    done = subprocess.run([str(folder / "probe")], capture_output=True, text=True, timeout=60)
    if done.returncode != 0:
        raise AssertionError(f"the probe failed: {done.returncode} {done.stderr}")
    return done.stdout


def small_model():
    rng = np.random.default_rng(3)
    tensors = [Tensor(DType.I8, (12,)), Tensor(DType.I8, (5, 12), Kind.WEIGHTS), Tensor(DType.I24, (5,), Kind.WEIGHTS),
               Tensor(DType.I8, (5,))]
    values = {1: rng.integers(-50, 51, (5, 12)), 2: rng.integers(-900, 901, 5)}
    return assemble(tensors, [Operation(Op.LINEAR, (0, 1, 2), 3, mult=200, shift=10)], [0], [3], values)


def fake_log(ticks=lambda i: 1000 + i, hz: int = 48_000_000) -> str:
    """A complete log with four samples of every kind, made up from a known cost."""
    lines = []
    for op, dtype in shapes.KINDS:
        for n in range(1, 5):
            lines.append(f"{op.name} {dtype} {n} {10 * n} 0 {ticks(len(lines))} 1")
    return "\n".join([f"waggle-probe 1 hz={hz} samples={len(lines)}", *lines, "run-overhead 7", "end", ""])


class Sampler(unittest.TestCase):
    def test_the_target_folder_still_offers_it(self) -> None:
        import shapes as old

        self.assertIs(old.KINDS, shapes.KINDS)
        self.assertIs(old.sample, shapes.sample)
        self.assertIs(old.chain, shapes.chain)


class Fit(unittest.TestCase):
    def test_known_costs_come_back(self) -> None:
        rows = [(n, n * m, n % 3) for n in range(1, 9) for m in (3, 7)]
        cycles = [100 + 5 * a + 2 * b + 11 * c for a, b, c in rows]
        coefficients, mean, worst = fitting.fit(rows, cycles)
        np.testing.assert_allclose(coefficients, [100, 5, 2, 11], rtol=1e-6)
        self.assertLess(worst, 1e-6)

    def test_no_coefficient_is_negative(self) -> None:
        rows = [(n, 0, 0) for n in range(1, 6)]
        coefficients, _, _ = fitting.fit(rows, [10 * n - 5 for n in range(1, 6)])
        self.assertGreaterEqual(min(coefficients), 0)


@unittest.skipUnless(CC, "needs a C compiler")
class Probe(unittest.TestCase):
    """One project of 2 samples per operation, built and run once."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.folder = temporary(cls)
        make.write_project(cls.folder, samples=2, seed=0, repeat=3)
        cls.log = build_and_run(cls.folder)
        (cls.folder / "log.txt").write_text(cls.log)

    def test_the_project(self) -> None:
        for name in (*SOURCES, "probe.h", "waggle_port.h", "README.md"):
            self.assertTrue((self.folder / name).is_file(), name)
        for source in (ROOT / "runtime").iterdir():
            if source.suffix in (".c", ".h"):
                self.assertEqual((self.folder / "runtime" / source.name).read_bytes(), source.read_bytes())
        readme = (self.folder / "README.md").read_text()
        for word in ("_POSIX_C_SOURCE", "WAGGLE_PORT_HZ", "waggle_port_ticks", "waggle probe read"):
            self.assertIn(word, readme)

    def test_the_log(self) -> None:
        lines = self.log.splitlines()
        count = 2 * len(shapes.KINDS)
        self.assertEqual(lines[0], f"waggle-probe 1 hz=1000000000 samples={count}")
        self.assertEqual(len(lines), count + 3)
        self.assertTrue(all(line.endswith(" 1") for line in lines[1:count + 1]), "not the twin's bytes")
        self.assertRegex(lines[-2], r"^run-overhead \d+$")
        self.assertEqual(lines[-1], "end")

    def test_read_gives_a_table_that_report_takes(self) -> None:
        out = self.folder / "here.toml"
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            code = cli.main(["read", str(self.folder / "log.txt"), "--name", "here", "--ram", "20000",
                             "--file", "50000", "--title", 'My "laptop"', "-o", str(out)])
        self.assertEqual(code, 0, said.getvalue())
        table = device.load(str(out))
        self.assertEqual((table["title"], table["clock_hz"], table["ram_bytes"], table["file_bytes"]),
                         ('My "laptop"', 1_000_000_000, 20000, 50000))
        self.assertNotIn("appvar_bytes", table)
        self.assertEqual({(row["op"], row["dtype"]) for row in table["op"]},
                         {(op.name, dtype) for op, dtype in shapes.KINDS})
        report = device.report(small_model(), str(out))
        self.assertEqual((report.label, report.file_limit, report.fits), ("measured", 50000, True))
        model = self.folder / "small.wgl"
        small_model().save(model)
        with contextlib.redirect_stdout(io.StringIO()) as said:
            self.assertEqual(waggle.cli.main(["report", str(model), "--device", str(out)]), 0)
        self.assertIn('My "laptop"', said.getvalue())

    def test_a_different_byte_is_refused(self) -> None:
        folder = temporary(self)
        shutil.copytree(self.folder, folder, dirs_exist_ok=True)
        path = folder / "probe_programs.c"
        text = path.read_text()
        start = text.index("probe_samples[]")
        rows = text[start:].split("\n")
        head, crc = rows[3].rsplit(", ", 1)          # sample 2
        rows[3] = f"{head}, 0x{int(crc.rstrip('ul},'), 16) ^ 1:08X}ul}},"
        path.write_text(text[:start] + "\n".join(rows))
        log = build_and_run(folder)
        (folder / "log.txt").write_text(log)
        out = folder / "no.toml"
        with contextlib.redirect_stderr(io.StringIO()) as said:
            code = cli.main(["read", str(folder / "log.txt"), "--name", "no", "--ram", "1", "--file", "1",
                             "-o", str(out)])
        op, dtype = shapes.KINDS[1]
        self.assertEqual(code, 1)
        self.assertIn(f"sample 2 ({op.name} {dtype}", said.getvalue())
        self.assertFalse(out.exists())


@unittest.skipUnless(CC, "needs a C compiler")
class TimeOneFile(unittest.TestCase):
    def test_a_model_is_timed_and_checked(self) -> None:
        folder = temporary(self)
        model = folder / "small.wgl"
        small_model().save(model)
        self.assertEqual(cli_quietly(["make", str(folder / "p"), "--time", str(model), "--repeat", "4"]), 0)
        log = build_and_run(folder / "p")
        size = model.stat().st_size
        self.assertEqual(log.splitlines()[0], f"waggle-probe-time 1 hz=1000000000 repeat=4 bytes={size}")
        timed = read.parse_time(log)
        self.assertEqual((timed.hz, timed.repeat, timed.bytes, timed.ok), (1_000_000_000, 4, size, True))
        self.assertGreater(timed.ticks, 0)

    def test_a_file_that_is_no_model(self) -> None:
        folder = temporary(self)
        (folder / "bad.wgl").write_bytes(b"nothing")
        with contextlib.redirect_stderr(io.StringIO()) as said:
            code = cli.main(["make", str(folder / "p"), "--time", str(folder / "bad.wgl")])
        self.assertEqual(code, 2)
        self.assertIn("bad.wgl", said.getvalue())


class BadLogs(unittest.TestCase):
    def test_a_number_too_long_is_a_log_error(self) -> None:
        text = "waggle-probe-time 1 hz=1000000000 repeat=4 bytes=10\nticks " + "9" * 400 + " 1\nend\n"
        with self.assertRaisesRegex(read.LogError, "digits"):
            read.parse_time(text)

    def test_ok_is_zero_or_one_in_a_timing_log(self) -> None:
        text = "waggle-probe-time 1 hz=1000000000 repeat=4 bytes=10\nticks 50 7\nend\n"
        with self.assertRaisesRegex(read.LogError, "ok is 0 or 1"):
            read.parse_time(text)


def cli_quietly(argv: list[str]) -> int:
    with contextlib.redirect_stdout(io.StringIO()):
        return cli.main(argv)


class Make(unittest.TestCase):
    def test_every_sample_fits_in_ram(self) -> None:
        programs = make.draw(samples=3, seed=0, ram=2000)
        self.assertEqual(len(programs), 3 * len(shapes.KINDS))
        self.assertLessEqual(max(s.memory for s in programs), 2000)

    def test_the_expected_crc_is_the_twins(self) -> None:
        sample = make.draw(samples=1, seed=0)[0]
        from waggle import interp
        from waggle.export.graph import unpack

        program = sample.program
        t = program.tensors[program.inputs[0]]
        machine = interp.Interpreter(program)
        machine.run(unpack(sample.inputs, t.dtype, t.shape))
        self.assertEqual(sample.crc, zlib.crc32(machine.tensor_bytes(program.outputs[0])))

    def test_refusals(self) -> None:
        folder = temporary(self)
        for settings, word in (({"ram": 8}, "--ram"), ({"samples": 0}, "--samples"), ({"repeat": 0}, "--repeat")):
            with self.assertRaisesRegex(ValueError, word):
                make.write_project(folder, **settings)

    def test_add_command(self) -> None:
        import argparse

        parser = argparse.ArgumentParser()
        cli.add_command(parser.add_subparsers())
        args = parser.parse_args(["probe", "make", "d", "--samples", "7"])
        self.assertEqual((args.samples, args.seed, args.repeat, args.ram), (7, 0, 5, 16384))
        self.assertTrue(callable(args.function))


class Logs(unittest.TestCase):
    def refused(self, text: str, words: str) -> None:
        with self.assertRaisesRegex(read.LogError, words):
            read.parse(text)

    def test_a_good_log_with_noise_around(self) -> None:
        log = read.parse("boot v2\r\n" + fake_log().replace("\n", "\r\n") + "bye\r\n")
        self.assertEqual((log.hz, len(log.samples), log.run_overhead), (48_000_000, 4 * len(shapes.KINDS), 7))

    def test_malformed_logs(self) -> None:
        good = fake_log()
        self.refused("", "no line starting with 'waggle-probe 1'")
        self.refused(good.replace("waggle-probe 1", "waggle-probe 9"), "version")
        self.refused(good.replace("hz=48000000", "hz=fast"), "line 1")
        self.refused(good.replace("end\n", ""), "cut off")
        self.refused(good.replace("run-overhead 7\n", ""), "run-overhead")
        self.refused(good.replace("LINEAR I8 1 10 0 1000 1\n", ""), "promises")
        self.refused(good.replace("LINEAR I8 1 10 0 1000 1", "LINEAR I8 1 10 0 1000"), "line 2")
        self.refused(good.replace("LINEAR I8 1 10 0 1000 1", "SPIN I8 1 10 0 1000 1"), "line 2.*SPIN")
        self.refused(good.replace("LINEAR I8 1 10 0 1000 1", "LINEAR I8 1 -10 0 1000 1"), "line 2")
        self.refused("waggle-probe-time 1 hz=1 repeat=1 bytes=1\nticks 3 1\nend\n", "timing")
        with self.assertRaisesRegex(read.LogError, "waggle-probe-time"):
            read.parse_time(good)

    def test_a_mismatch_names_the_first_sample(self) -> None:
        bad = fake_log().replace("1005 1\n", "1005 0\n").replace("1009 1\n", "1009 0\n")
        with self.assertRaisesRegex(read.MismatchError, r"sample 5 \(LINEAR I4, outputs 2, terms 20, calls 0\)"):
            read.parse(bad)

    def test_ticks_become_the_table(self) -> None:
        log = read.parse(fake_log(lambda i: 50 + 3 * (i % 4 + 1), hz=1000))
        table = tomllib.loads(read.table(log, "slow", ram=100, file=200))
        self.assertEqual((table["title"], table["clock_hz"], table["run_overhead_cycles"]), ("slow", 1000, 7))
        row = table["op"][0]
        self.assertAlmostEqual(row["a"] + row["b"] * 2 + row["c"] * 20, 56, places=2)
        self.assertEqual(row["samples"], 4)

    def test_a_timer_too_coarse(self) -> None:
        with self.assertRaisesRegex(read.LogError, "coarse"):
            read.table(read.parse(fake_log(lambda i: 0)), "x", ram=1, file=1)
        log = read.parse(fake_log(lambda i: 0 if i == 0 else 100))
        self.assertEqual(tomllib.loads(read.table(log, "x", ram=1, file=1))["op"][0]["samples"], 3)


class Devices(unittest.TestCase):
    def table(self, folder: Path, limits: str) -> str:
        path = folder / "tiny.toml"
        text = read.table(read.parse(fake_log()), "tiny", ram=4000, file=60)
        path.write_text(text.replace("file_bytes = 60", limits))
        return str(path)

    def test_the_file_limit(self) -> None:
        for limits, words, limit in (("file_bytes = 60", "largest model file", 60),
                                     ("appvar_bytes = 61", "AppVar", 61),
                                     ("file_bytes = 62\nappvar_bytes = 63", "largest model file", 62)):
            report = device.report(small_model(), self.table(temporary(self), limits))
            self.assertEqual((report.file_limit, report.fits), (limit, False))
            self.assertIn(words, report.reasons[-1])

    def test_paths_and_errors(self) -> None:
        folder = temporary(self)
        path = self.table(folder, "file_bytes = 60")
        self.assertIs(device.load(path), device.load(f"{folder}/../{folder.name}/tiny.toml"))
        with self.assertRaisesRegex(ValueError, "no file"):
            device.load(str(folder / "missing.toml"))
        with self.assertRaisesRegex(ValueError, "file_bytes"):
            device.load(self.table(temporary(self), ""))
        with self.assertRaisesRegex(ValueError, "unknown device"):
            device.load("abacus")

    def test_embedding_rows_count_as_measured(self) -> None:
        rng = np.random.default_rng(0)
        for code in (Op.EMBED, Op.EMBED_SUM):
            program, _ = shapes.sample(code, "I8", rng)
            self.assertEqual(device.report(program).label, "measured", code.name)


if __name__ == "__main__":
    unittest.main()
