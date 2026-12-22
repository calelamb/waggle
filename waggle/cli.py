"""The command ``waggle``: look at a .wgl file, check it, run it, and get it onto a calculator.

>>> from waggle.cli import main
>>> main(["info", "digits.wgl"])

Exit codes: 0 done; 1 the model was refused, does not fit or the engines differ; 2 the command
could not be carried out (bad usage, unreadable file, a part of waggle that is not there).
"""
from __future__ import annotations

import argparse
import importlib
import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

from waggle import __version__, interp, learn
from waggle.export import FormatError, Reason, from_bytes, with_learned
from waggle.export.checks import weight_values
from waggle.export.graph import DType, Program, pack, unpack
from waggle.export.learnblock import layout, read_rows
from waggle.probe.cli import add_command as add_probe
from waggle.prove.cli import add_command as add_prove

CLOCK_HZ = 48_000_000
FLAG_NAMES = {1: "RELU", 2: "WIDE", 4: "CAUSAL"}
# Reasons the C runtime may give that Python's Reason does not list.
C_ONLY_REASONS = {10: "ID", 11: "START", 12: "RANGE", 13: "LEARN"}

Calls = list[list[np.ndarray]]      # for each call, one array per input
Outputs = list[list[bytes]]         # for each call, the stored bytes of each output


class CliError(Exception):
    """A message for the user and the exit code that goes with it."""

    def __init__(self, message: str, code: int = 2) -> None:
        super().__init__(message)
        self.code = code


def reason_name(number: int) -> str:
    try:
        return Reason(number).name
    except ValueError:
        return C_ONLY_REASONS.get(number, "UNKNOWN")


def c_host() -> ModuleType:
    """The ctypes host. It builds the C runtime with `cc` the first time it is used."""
    return importlib.import_module("waggle.runtime.host")


def optional(module: str, command: str) -> ModuleType:
    """A part of waggle that may be missing from this install."""
    try:
        return importlib.import_module(module)
    except ImportError as error:
        raise CliError(f"waggle {command} needs {module}, which this install does not have ({error})") from None


def read_file(path: str) -> bytes:
    try:
        return Path(path).read_bytes()
    except OSError as error:
        raise CliError(f"cannot read {path}: {error.strerror}") from None


def open_model(path: str) -> tuple[bytes, Program]:
    data = read_file(path)
    try:
        return data, from_bytes(data)
    except FormatError as error:
        raise CliError(f"{path} is refused, reason {int(error.reason)} ({error})", 1) from None


# ---- info ----

def _shape(shape: tuple[int, ...]) -> str:
    return "[" + ",".join(str(d) for d in shape) + "]"


def _table(rows: list[tuple[str, ...]]) -> str:
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    return "\n".join("  " + "  ".join(c.ljust(w) for c, w in zip(row, widths)).rstrip() for row in rows)


def _tensor_rows(program: Program) -> list[tuple[str, ...]]:
    head = ("#", "kind", "dtype", "shape", "offset", "bytes", "scale")
    return [head] + [
        (f"t{i}", t.kind.name.lower(), t.dtype.name, _shape(t.shape), str(t.offset), str(t.nbytes), f"{t.scale:.6g}")
        for i, t in enumerate(program.tensors)
    ]


def _flags(flags: int) -> str:
    return "+".join(name for bit, name in FLAG_NAMES.items() if flags & bit) or "-"


def _operation_rows(program: Program) -> list[tuple[str, ...]]:
    head = ("#", "operation", "inputs", "output", "flags", "mult", "shift", "params")
    return [head] + [
        (str(i), op.code.name, " ".join(f"t{n}" for n in op.inputs), f"t{op.output}", _flags(op.flags),
         str(op.mult), str(op.shift), " ".join(str(p) for p in op.params))
        for i, op in enumerate(program.ops)
    ]


def _ports(program: Program, label: str, numbers: tuple[int, ...]) -> list[str]:
    tensors = [(n, program.tensors[n]) for n in numbers]
    return [f"{label} {i}: t{n} {t.dtype.name} {_shape(t.shape)}, scale {t.scale:.6g}"
            for i, (n, t) in enumerate(tensors)]


def describe(path: str, data: bytes, program: Program) -> str:
    weights = len(program.weights)
    lines = [
        f"{path}: WGL1, {len(program.tensors)} tensors, {len(program.ops)} operations",
        f"file {len(data)} bytes: header 32, tables {len(data) - 32 - weights}, weights {weights}",
        f"arena {program.arena_size} bytes, state {program.state_size} bytes, "
        f"memory to provide {program.arena_size + program.state_size} bytes",
    ]
    if data[30]:
        lines.append(f"trainable layers (learning on the device): {data[30]}")
    lines += _ports(program, "input", program.inputs) + _ports(program, "output", program.outputs)
    lines += ["", "tensors", _table(_tensor_rows(program)), "", "operations", _table(_operation_rows(program))]
    return "\n".join(lines)


def cmd_info(args: argparse.Namespace) -> int:
    data, program = open_model(args.model)
    print(describe(args.model, data, program))
    return 0


# ---- check ----

def check_python(data: bytes) -> tuple[bool, str]:
    try:
        from_bytes(data)
    except FormatError as error:
        return False, f"refused, reason {int(error.reason)} ({error})"
    return True, "OK"


def check_c(data: bytes) -> tuple[bool | None, str]:
    """True or False for the runtime's answer, None if it could not be asked."""
    try:
        host = c_host()
        host.Model(data)
    except (ImportError, OSError) as error:
        return None, f"not checked ({error})"
    except RuntimeError as error:
        number = getattr(error, "reason", None)
        if number is None:
            return None, f"not checked ({error})"
        return False, f"refused, reason {number} ({reason_name(number)})"
    return True, "OK"


def cmd_check(args: argparse.Namespace) -> int:
    data = read_file(args.model)
    python_ok, python_says = check_python(data)
    c_ok, c_says = check_c(data)
    print(f"Python:    {python_says}")
    print(f"C runtime: {c_says}")
    return 0 if python_ok and c_ok is not False else 1


# ---- inputs and the two engines ----

def _one_input(path: str, shape: tuple[int, ...]) -> list[np.ndarray]:
    """One array for each call: a file with one more dimension in front holds several calls."""
    try:
        array = np.load(path, allow_pickle=False)
    except (OSError, ValueError) as error:
        raise CliError(f"cannot read {path}: {error}") from None
    if array.ndim == len(shape) + 1 and array.shape[1:] == shape and len(array):
        return list(array)
    if array.size == int(np.prod(shape)) and array.ndim <= len(shape):
        return [array]
    raise CliError(f"{path} has shape {_shape(array.shape)}, the model takes {_shape(shape)} "
                   "(or a row of calls of that shape)")


def load_calls(program: Program, paths: Sequence[str]) -> Calls:
    """The stored numbers of every input of every call. Without files: one call with zeros."""
    wanted = [program.tensors[n] for n in program.inputs]
    if not paths:
        print("no --input: running once with zeros", file=sys.stderr)
        return [[np.zeros(t.shape, dtype=np.int64) for t in wanted]]
    if len(paths) != len(wanted):
        raise CliError(f"the model takes {len(wanted)} inputs, --input got {len(paths)} files")
    columns = [_one_input(path, t.shape) for path, t in zip(paths, wanted)]
    if len({len(c) for c in columns}) != 1:
        raise CliError("the input files hold different numbers of calls")
    try:
        return [[interp.quantize_input(v, t.dtype, t.scale).reshape(t.shape) for v, t in zip(row, wanted)]
                for row in zip(*columns)]
    except ValueError as error:
        raise CliError(str(error)) from None


def run_python(program: Program, calls: Calls) -> Outputs:
    machine = interp.Interpreter(program)
    found = []
    for inputs in calls:
        try:
            machine.run(*inputs)
        except ValueError as error:
            raise CliError(f"the interpreter refused: {error}", 1) from None
        found.append([machine.tensor_bytes(n) for n in program.outputs])
    return found


def stored_bytes(program: Program, inputs: list[np.ndarray]) -> list[bytes]:
    return [pack(v, program.tensors[n].dtype) for n, v in zip(program.inputs, inputs)]


def run_c(data: bytes, program: Program, calls: Calls) -> Outputs:
    found = []
    try:
        model = c_host().Model(data)
        for inputs in calls:
            model.run(*stored_bytes(program, inputs))
            found.append([model.output(i) for i in range(len(program.outputs))])
    except (ImportError, OSError) as error:
        raise CliError(f"the C runtime is not available: {error}") from None
    except RuntimeError as error:
        raise CliError(f"the C runtime failed: {error}", 1) from None
    return found


def _values(program: Program, output: int, data: bytes, raw: bool) -> str:
    t = program.tensors[program.outputs[output]]
    numbers = unpack(data, t.dtype, t.shape)
    if not raw and t.dtype in (DType.I8, DType.I16):
        numbers = numbers * t.scale
    return np.array2string(numbers, precision=4, suppress_small=True, separator=", ", threshold=200)


def show_outputs(program: Program, found: Outputs, raw: bool) -> None:
    for call, outputs in enumerate(found):
        for i, data in enumerate(outputs):
            prefix = f"call {call}, " if len(found) > 1 else ""
            print(f"{prefix}output {i}: {_values(program, i, data, raw)}")


def cmd_run(args: argparse.Namespace) -> int:
    data, program = open_model(args.model)
    calls = load_calls(program, args.input or [])
    if args.c and not args.both:
        show_outputs(program, run_c(data, program, calls), args.raw)
        return 0
    found = run_python(program, calls)
    show_outputs(program, found, args.raw)
    if not args.both:
        return 0
    other = run_c(data, program, calls)
    differing = [(call, i) for call, (a, b) in enumerate(zip(found, other))
                 for i, (x, y) in enumerate(zip(a, b)) if x != y]
    if differing:
        print(f"C and Python DIFFER, first at call {differing[0][0]}, output {differing[0][1]}")
        return 1
    print(f"C and Python: same bytes ({len(found)} calls)")
    return 0


# ---- the calculator ----

def cmd_report(args: argparse.Namespace) -> int:
    device = optional("waggle.device", "report")
    _, program = open_model(args.model)
    try:
        report = device.report(program, device=args.device)
    except (ValueError, KeyError, OSError) as error:
        raise CliError(f"no report: {error}") from None
    print(str(report))
    return 0 if report.fits else 1


def cmd_pack(args: argparse.Namespace) -> int:
    ti = optional("waggle.export.ti", "pack")
    data, _ = open_model(args.model)
    target = Path(args.output or f"{args.name}.8xv")
    try:
        packed = ti.to_8xv(data, args.name, archived=True)
        target.write_bytes(packed)
    except (ValueError, OSError) as error:
        raise CliError(f"not packed: {error}", 1) from None
    print(f"wrote {target} ({len(packed)} bytes), archived AppVar {args.name}")
    return 0


def cycles_of(result: Any) -> int | None:
    """The cycle count in what a target's run() returned: a number, a mapping or an object."""
    if isinstance(result, dict):
        result = result.get("cycles")
    else:
        result = getattr(result, "cycles", result)
    return int(result) if isinstance(result, (int, np.integer)) else None


def cmd_bench(args: argparse.Namespace) -> int:
    target = optional("waggle.targets.ti84ce", "bench")
    data, program = open_model(args.model)
    if not target.available():
        raise CliError("the TI-84 CE toolchain or emulator was not found (set WAGGLE_CEDEV and WAGGLE_CEMU)")
    inputs = stored_bytes(program, load_calls(program, args.input or [])[0])
    try:
        result = target.run(data, inputs, repeat=args.repeat)
    except (RuntimeError, ValueError, OSError) as error:
        raise CliError(f"the bench failed: {error}", 1) from None
    cycles = cycles_of(result)
    if cycles is None:
        print(result)
        return 0
    print(f"{cycles} cycles, {cycles / CLOCK_HZ * 1000:.3f} ms at {CLOCK_HZ // 1_000_000} MHz")
    return 0


# ---- what a device learned ----

def read_block(path: str) -> bytes:
    """A learn memory from a file: the payload of an AppVar (.8xv), else the bytes as they are."""
    data = read_file(path)
    ti = optional("waggle.export.ti", "learned")
    if not data.startswith(ti.SIGNATURE):
        return data
    try:
        return ti.from_8xv(data)[1]
    except ValueError as error:
        raise CliError(f"{path} is refused: {error}", 1) from None


def open_block(program: Program, path: str) -> interp.Interpreter:
    """The twin with the block attached, after the checks of wgl_learn_resume."""
    twin = interp.Interpreter(program)
    try:
        twin.learn_resume(read_block(path))
    except FormatError as error:
        raise CliError(f"{path} is refused, reason {int(error.reason)} ({error})", 1) from None
    return twin


def _changes(program: Program, block: bytes) -> list[str]:
    """For each learning layer, how far its weights are from the file, in stored steps."""
    lines = []
    for layer in layout(program):
        then = weight_values(program, program.ops[layer.op].inputs[1])
        moved = np.abs(read_rows(block, layer)[0] - then)
        lines.append(f"operation {layer.op}, weights {_shape(then.shape)}: {int((moved > 0).sum())} of "
                     f"{moved.size} differ from the file, mean |change| {moved.mean():.3f}")
    return lines


def _check_log(program: Program, block: bytes, path: str) -> bool:
    try:
        log = learn.Log.load(path)
        verdict = learn.verify(program, block, log.inputs, log.targets)
    except (OSError, ValueError) as error:
        raise CliError(f"cannot check the log {path}: {error}") from None
    if verdict.same:
        print(f"log: the same, byte for byte, after replaying {verdict.steps} examples")
        return True
    where = verdict.first_difference
    found = "where they parted can't be told" if where is None else f"they parted at example {where} (from 0)"
    print(f"log: NOT the same after replaying {verdict.steps} examples; {found}")
    return False


def cmd_learned(args: argparse.Namespace) -> int:
    _, program = open_model(args.model)
    twin = open_block(program, args.block)
    block = twin.learn_block()
    print(f"steps {twin.steps}, rows skipped {twin.skipped}, receipt {twin.receipt:08x}")
    print("\n".join(_changes(program, block)))
    if args.log and not _check_log(program, block, args.log):
        return 1                                # what the log does not explain is not written out
    if args.freeze:
        try:
            with_learned(program, block).save(args.freeze)
        except (ValueError, OSError) as error:
            raise CliError(f"not written: {error}", 1) from None
        print(f"wrote {args.freeze} with the learned weights")
    return 0


# ---- the parser ----

def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _add_commands(commands: argparse._SubParsersAction) -> None:
    def command(name: str, function: Any, text: str) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=text, description=text)
        sub.add_argument("model", metavar="MODEL.wgl")
        sub.set_defaults(function=function)
        return sub

    command("info", cmd_info, "show the header, tensors, operations and sizes")
    command("check", cmd_check, "validate the file in Python and in the C runtime")
    run = command("run", cmd_run, "run the model and print its outputs")
    run.add_argument("--input", nargs="+", action="extend", metavar="X.npy",
                     help="one file per model input; an extra first dimension means one call per row")
    engine = run.add_mutually_exclusive_group()
    engine.add_argument("--c", action="store_true", help="run in the C runtime instead of the interpreter")
    engine.add_argument("--both", action="store_true", help="run in both and compare the bytes")
    run.add_argument("--raw", action="store_true", help="print the stored whole numbers, not value = scale * number")
    report = command("report", cmd_report, "say whether the model fits a device and how long it takes")
    report.add_argument("--device", default="ti84ce", help="a known name or a device table (.toml) from waggle probe")
    packer = command("pack", cmd_pack, "write the model as a calculator AppVar")
    packer.add_argument("--name", required=True, help="name of the AppVar")
    packer.add_argument("-o", "--output", metavar="FILE.8xv")
    bench = command("bench", cmd_bench, "count cycles on the emulated TI-84 Plus CE")
    bench.add_argument("--input", nargs="+", action="extend", metavar="X.npy")
    bench.add_argument("--repeat", type=_positive, default=1)
    learned = command("learned", cmd_learned, "look at what a device learned, and check it")
    learned.add_argument("block", metavar="BLOCK", help="the learn memory, as an AppVar (.8xv) or raw bytes")
    learned.add_argument("--log", metavar="EXAMPLES.npz", help="arrays 'inputs' and 'targets': replay and compare")
    learned.add_argument("--freeze", metavar="OUT.wgl", help="write the model with the learned weights")
    add_prove(commands)
    add_probe(commands)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="waggle", description="Tools for Waggle .wgl models.")
    parser.add_argument("--version", action="version", version=f"waggle {__version__}")
    _add_commands(parser.add_subparsers(title="commands", required=True, metavar="COMMAND"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.function(args)
    except CliError as error:
        print(f"waggle: {error}", file=sys.stderr)
        return error.code
