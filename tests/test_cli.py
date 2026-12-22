"""The command ``waggle``. Parts that another install may lack are stood in for with fakes."""
from __future__ import annotations

import contextlib
import io
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from opcases import counter
from waggle import cli
from waggle.export.graph import DType, Kind, Op, Operation, Tensor, assemble

ROOT = Path(__file__).resolve().parents[1]
HAS_CC = shutil.which("cc") is not None


def linear_model() -> bytes:
    """Two outputs: out0 = in0 + in1, out1 = in2 - in3."""
    tensors = [Tensor(DType.I8, (4,), scale=0.5), Tensor(DType.I8, (2, 4), Kind.WEIGHTS),
               Tensor(DType.I8, (2,), scale=0.25)]
    program = assemble(tensors, [Operation(Op.LINEAR, (0, 1), 2, mult=1, shift=1)], [0], [2],
                       values={1: np.array([[2, 2, 0, 0], [0, 0, 2, -2]])})
    return program.to_bytes()


class Command(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.model = self.save("model.wgl", linear_model())

    def save(self, name: str, data: bytes) -> str:
        path = self.folder / name
        path.write_bytes(data)
        return str(path)

    def npy(self, name: str, value: object) -> str:
        path = self.folder / name
        np.save(path, np.asarray(value))
        return str(path)

    def call(self, *args: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(list(args))
        return code, out.getvalue(), err.getvalue()


class InfoAndCheck(Command):
    def test_info_lists_everything(self) -> None:
        code, out, _ = self.call("info", self.model)
        self.assertEqual(code, 0)
        for part in ("LINEAR", "weights", "[2,4]", "arena", "memory to provide", "input 0: t0 I8 [4]"):
            self.assertIn(part, out)
        self.assertIn(f"file {len(linear_model())} bytes", out)

    def test_check_accepts_a_good_file(self) -> None:
        code, out, _ = self.call("check", self.model)
        self.assertEqual(code, 0)
        self.assertIn("Python:    OK", out)
        if HAS_CC:
            self.assertIn("C runtime: OK", out)

    def test_check_names_the_reason(self) -> None:
        data = bytearray(linear_model())
        data[-1] ^= 1
        code, out, _ = self.call("check", self.save("bad.wgl", bytes(data)))
        self.assertEqual(code, 1)
        self.assertIn("reason 3 (CRC", out)
        if HAS_CC:
            self.assertIn("C runtime: refused, reason 3 (CRC)", out)

    def test_info_refuses_a_damaged_file(self) -> None:
        code, _, err = self.call("info", self.save("short.wgl", b"WGL1"))
        self.assertEqual(code, 1)
        self.assertIn("reason 1", err)

    def test_a_missing_file(self) -> None:
        for command in ("info", "check", "run"):
            code, _, err = self.call(command, str(self.folder / "none.wgl"))
            self.assertEqual(code, 2, command)
            self.assertIn("cannot read", err)


class Run(Command):
    def test_values_and_raw(self) -> None:
        x = self.npy("x.npy", np.array([1.0, 2.0, 3.0, 1.0], dtype=np.float32))
        code, out, _ = self.call("run", self.model, "--input", x)
        self.assertEqual(code, 0)
        self.assertIn("[1.5, 1. ]", out)
        code, out, _ = self.call("run", self.model, "--input", x, "--raw")
        self.assertIn("[6, 4]", out)

    def test_several_calls_keep_the_state(self) -> None:
        model = self.save("counter.wgl", counter().to_bytes())
        x = self.npy("steps.npy", np.array([[3, -3], [3, -3]]))
        code, out, _ = self.call("run", model, "--input", x, "--raw")
        self.assertEqual(code, 0)
        self.assertIn("call 1, output 0: [ 6, -6]", out)

    def test_without_input_it_runs_on_zeros(self) -> None:
        code, out, err = self.call("run", self.model, "--raw")
        self.assertEqual((code, "zeros" in err), (0, True))
        self.assertIn("[0, 0]", out)

    def test_wrong_inputs(self) -> None:
        for paths in ([self.npy("a.npy", [1.0, 2.0])], [self.npy("b.npy", np.zeros(4))] * 2, ["none.npy"]):
            code, _, err = self.call("run", self.model, "--input", *paths)
            self.assertEqual(code, 2, err)

    @unittest.skipUnless(HAS_CC, "needs a C compiler")
    def test_c_and_both(self) -> None:
        x = self.npy("x.npy", np.array([[1, 2, 3, 4], [5, 6, 7, 8]]))
        python = self.call("run", self.model, "--input", x)
        in_c = self.call("run", self.model, "--input", x, "--c")
        self.assertEqual((in_c[0], in_c[1]), (0, python[1]))
        code, out, _ = self.call("run", self.model, "--input", x, "--both")
        self.assertEqual(code, 0)
        self.assertIn("same bytes (2 calls)", out)

    def test_a_difference_is_reported(self) -> None:
        with mock.patch.object(cli, "run_c", return_value=[[b"\x09\x09"]]):
            code, out, _ = self.call("run", self.model, "--both")
        self.assertEqual(code, 1)
        self.assertIn("DIFFER", out)


class Missing(Command):
    def test_each_command_says_what_is_missing(self) -> None:
        for module, args in (("waggle.device", ("report",)), ("waggle.export.ti", ("pack", "--name", "A")),
                             ("waggle.targets.ti84ce", ("bench",))):
            with self.subTest(module), mock.patch.dict(sys.modules, {module: None}):
                code, _, err = self.call(args[0], self.model, *args[1:])
                self.assertEqual(code, 2)
                self.assertIn(module, err)
                self.assertEqual(len(err.strip().splitlines()), 1)


class Calculator(Command):
    def test_report_prints_and_fails_when_it_does_not_fit(self) -> None:
        for fits, expected in ((True, 0), (False, 1)):
            report = mock.MagicMock(fits=fits)
            report.__str__.return_value = f"fits: {fits}"
            fake = SimpleNamespace(report=mock.Mock(return_value=report))
            with mock.patch.dict(sys.modules, {"waggle.device": fake}):
                code, out, _ = self.call("report", self.model, "--device", "ti84ce")
            self.assertEqual((code, out.strip()), (expected, f"fits: {fits}"))
            self.assertEqual(fake.report.call_args.kwargs, {"device": "ti84ce"})

    def test_pack_writes_the_file(self) -> None:
        fake = SimpleNamespace(to_8xv=mock.Mock(return_value=b"PACKED"))
        target = self.folder / "out.8xv"
        with mock.patch.dict(sys.modules, {"waggle.export.ti": fake}):
            code, out, _ = self.call("pack", self.model, "--name", "DIGITS", "-o", str(target))
        self.assertEqual((code, target.read_bytes()), (0, b"PACKED"))
        fake.to_8xv.assert_called_once_with(linear_model(), "DIGITS", archived=True)
        self.assertIn("6 bytes", out)

    def test_pack_passes_on_a_refusal(self) -> None:
        fake = SimpleNamespace(to_8xv=mock.Mock(side_effect=ValueError("name too long")))
        with mock.patch.dict(sys.modules, {"waggle.export.ti": fake}):
            code, _, err = self.call("pack", self.model, "--name", "DIGITS", "-o", str(self.folder / "o.8xv"))
        self.assertEqual(code, 1)
        self.assertIn("name too long", err)

    def test_bench_prints_cycles_and_time(self) -> None:
        for result in (96000, {"cycles": 96000}, SimpleNamespace(cycles=96000)):
            fake = SimpleNamespace(available=lambda: True, run=mock.Mock(return_value=result))
            with mock.patch.dict(sys.modules, {"waggle.targets.ti84ce": fake}):
                code, out, _ = self.call("bench", self.model, "--repeat", "3")
            self.assertEqual(code, 0)
            self.assertIn("96000 cycles, 2.000 ms at 48 MHz", out)
            fake.run.assert_called_once_with(linear_model(), [bytes(4)], repeat=3)

    def test_bench_without_a_toolchain(self) -> None:
        fake = SimpleNamespace(available=lambda: False)
        with mock.patch.dict(sys.modules, {"waggle.targets.ti84ce": fake}):
            code, _, err = self.call("bench", self.model)
        self.assertEqual(code, 2)
        self.assertIn("WAGGLE_CEDEV", err)


class Module(unittest.TestCase):
    def test_python_dash_m(self) -> None:
        done = subprocess.run([sys.executable, "-m", "waggle", "--help"], cwd=ROOT, capture_output=True,
                              text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)
        for name in ("info", "check", "run", "report", "pack", "bench", "learned", "probe", "prove"):
            self.assertIn(name, done.stdout)


class Probe(Command):
    def test_probe_make_writes_a_project(self) -> None:
        target = self.folder / "probe"
        code, _, err = self.call("probe", "make", str(target), "--samples", "1")
        self.assertEqual(code, 0, err)
        self.assertTrue((target / "probe_main.c").is_file())
        self.assertTrue((target / "waggle_port.h").is_file())

    def test_report_takes_a_device_table_by_path(self) -> None:
        from waggle import device
        table = device.DEVICES / "ti84ce.toml"
        code, out, err = self.call("report", self.model, "--device", str(table))
        self.assertEqual(code, 0, err)
        self.assertIn("one run:", out)


if __name__ == "__main__":
    unittest.main()
