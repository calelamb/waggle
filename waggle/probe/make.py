"""Writes the C project of the probe (DESIGN.md, section 16): the runtime, the programs and what to expect."""

from __future__ import annotations

import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .. import device, interp
from ..export.fileformat import from_bytes
from ..export.graph import Program, unpack
from . import shapes

RUNTIME = Path(__file__).resolve().parents[1] / "runtime"
TEMPLATES = Path(__file__).resolve().with_name("templates")
SHARED = ("probe.h", "probe_common.c", "port_host.c", "waggle_port.h", "README.md")
TRIES = 1000                 # shapes drawn for one sample before --ram is called too small
BYTES_PER_LINE = 24


@dataclass(frozen=True)
class Sample:
    op: str
    dtype: str
    program: Program
    inputs: bytes                # all inputs joined; empty: zeros
    features: tuple[int, int, int]
    crc: int                     # of the output bytes the twin gives

    @property
    def memory(self) -> int:
        return self.program.arena_size + self.program.state_size


@dataclass(frozen=True)
class Summary:
    samples: int
    memory_bytes: int            # the static memory of the project
    const_bytes: int             # programs and inputs, which the toolchain has to put in flash


def _expected_crc(program: Program, inputs: bytes) -> int:
    values, at = [], 0
    for index in program.inputs:
        t = program.tensors[index]
        piece = inputs[at:at + t.nbytes] if inputs else bytes(t.nbytes)
        values.append(unpack(piece, t.dtype, t.shape))
        at += t.nbytes
    machine = interp.Interpreter(program)
    machine.run(*values)
    return zlib.crc32(b"".join(machine.tensor_bytes(i) for i in program.outputs))


def _sample(name: str, dtype: str, program: Program, inputs: bytes) -> Sample:
    counted = device.features(program, program.ops[0])
    return Sample(name, dtype, program, inputs, counted, _expected_crc(program, inputs))


def _fitting_shape(op, dtype: str, rng: np.random.Generator, ram: int) -> Sample:
    for _ in range(TRIES):
        program, inputs = shapes.sample(op, dtype, rng)
        if program.arena_size + program.state_size <= ram:
            return _sample(op.name, dtype, program, inputs)
    raise ValueError(f"--ram {ram} is too small: no {op.name} {dtype} sample fits in it")


def draw(samples: int = 30, seed: int = 0, ram: int = 16384) -> list[Sample]:
    """`samples` programs of every kind, each with arena and state of at most `ram` bytes."""
    if samples < 1:
        raise ValueError("--samples must be at least 1")
    rng = np.random.default_rng(seed)
    return [_fitting_shape(op, dtype, rng, ram) for op, dtype in shapes.KINDS for _ in range(samples)]


def _array(name: str, data: bytes) -> str:
    lines = (",".join(str(b) for b in data[at:at + BYTES_PER_LINE]) for at in range(0, len(data), BYTES_PER_LINE))
    return f"static const uint8_t {name}[{len(data)}] = {{\n" + ",\n".join(lines) + "\n};\n"


def _row(sample: Sample, size: int, model: str, inputs: str) -> str:
    outputs, terms, calls = sample.features
    data = f"{inputs}, {len(sample.inputs)}ul" if sample.inputs else "NULL, 0ul"
    return (f'{{"{sample.op}", "{sample.dtype}", {outputs}ul, {terms}ul, {calls}ul, {model}, {size}ul, {data}, '
            f"0x{sample.crc:08X}ul}}")


def _programs_c(samples: Sequence[Sample], chain: Sample | None, repeat: int) -> tuple[str, Summary]:
    """probe_programs.c, and how much it holds."""
    everything = [*samples, *([chain] if chain else [])]
    parts = ["/* Written by `waggle probe make`. */\n#include <stddef.h>\n\n#include \"probe.h\"\n\n"]
    rows, const_bytes = [], 0
    for i, sample in enumerate(everything):
        model = sample.program.to_bytes()
        parts.append(_array(f"model_{i}", model))
        if sample.inputs:
            parts.append(_array(f"inputs_{i}", sample.inputs))
        rows.append(_row(sample, len(model), f"model_{i}", f"inputs_{i}"))
        const_bytes += len(model) + len(sample.inputs)
    memory = max(1, *(s.memory for s in everything))
    table = ",\n".join(rows[:len(samples)])
    parts.append(f"\nconst probe_sample_t probe_samples[] = {{\n{table}\n}};\n")
    if chain:
        parts.append(f"const probe_sample_t probe_chain = {rows[-1]};\n")
    parts.append(f"const uint32_t probe_count = {len(samples)}ul;\nconst uint32_t probe_repeat = {repeat}ul;\n\n"
                 f"static union {{\n    uint32_t align;\n    uint8_t bytes[{memory}ul];\n}} memory;\n"
                 f"uint8_t *const probe_memory = memory.bytes;\nconst uint32_t probe_memory_bytes = {memory}ul;\n")
    return "".join(parts), Summary(len(samples), memory, const_bytes)


def _write(folder: Path, programs: str, main: str) -> None:
    """The files of the project. The runtime is copied afresh, so a second `make` leaves nothing stale."""
    runtime = folder / "runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    if (folder / "probe_main.c").is_file():
        for old in (*runtime.glob("*.c"), *runtime.glob("*.h")):
            old.unlink()
    for source in sorted((*RUNTIME.glob("*.c"), *RUNTIME.glob("*.h"))):
        (runtime / source.name).write_bytes(source.read_bytes())
    for name in SHARED:
        (folder / name).write_bytes((TEMPLATES / name).read_bytes())
    (folder / "probe_main.c").write_bytes((TEMPLATES / main).read_bytes())
    (folder / "probe_programs.c").write_text(programs)


def _check_repeat(repeat: int) -> None:
    if repeat < 1:
        raise ValueError("--repeat must be at least 1")


def write_project(folder: str | Path, samples: int = 30, seed: int = 0, repeat: int = 5,
                  ram: int = 16384) -> Summary:
    """The project that measures single operations."""
    _check_repeat(repeat)
    drawn = draw(samples, seed, ram)
    program, inputs = shapes.chain()
    chain = _sample("CHAIN", "I8", program, inputs)
    if chain.memory > ram:
        raise ValueError(f"--ram {ram} is too small: the run overhead model needs {chain.memory}")
    programs, summary = _programs_c(drawn, chain, repeat)
    _write(Path(folder), programs, "probe_main.c")
    return summary


def write_timing_project(folder: str | Path, model: str | Path, repeat: int = 5) -> Summary:
    """The project that times whole runs of one .wgl file, with inputs of zeros."""
    _check_repeat(repeat)
    try:
        program = from_bytes(Path(model).read_bytes())
    except ValueError as error:
        raise ValueError(f"{model} is refused: {error}") from None
    timed = Sample("MODEL", "-", program, b"", (0, 0, 0), _expected_crc(program, b""))
    programs, summary = _programs_c([timed], None, repeat)
    _write(Path(folder), programs, "time_main.c")
    return summary
