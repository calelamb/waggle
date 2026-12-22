"""Measures cycles per operation on the emulated eZ80 and writes waggle/devices/ti84ce.toml.

usage: WAGGLE_CEDEV=... WAGGLE_CEMU=... python targets/ti84ce/measure.py [--samples 60] [--seed 0] [--out FILE] [--kernels asm|c]

How: one program per sample, with one operation of a random shape, run once on a fresh start. The harness reads the
eZ80's 48 MHz hardware timer just before and after wgl_step, and takes off what two reads cost. The weights lie in
flash, so the sample pays for the serial flash cache as a model in an archived AppVar does (the first run; a model
under 8 KB that runs again is a little faster). Then, per operation and dtype,
cycles = a + b*outputs + c*terms + d*calls is fitted by least squares on the relative error, without negative
coefficients (waggle.device.features says what the three counts are).
"""

from __future__ import annotations

import argparse
import datetime
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from shapes import KINDS, sample  # noqa: E402
from waggle import device  # noqa: E402
from waggle.export.graph import Op  # noqa: E402
from waggle.targets import ti84ce  # noqa: E402
from waggle.targets._ti84ce_build import emulator, toolchain_version  # noqa: E402

OUT = ROOT / "waggle" / "devices" / "ti84ce.toml"
BATCH = 40


def measure(programs: list, built) -> tuple[list[int], dict]:
    """Cycles of the single operation of every program."""
    cycles, info = [], {}
    for at in range(0, len(programs), BATCH):
        jobs = []
        for program, inputs in programs[at:at + BATCH]:
            jobs.append(ti84ce.Job(program.to_bytes(), (inputs,), ti84ce.PROFILE))
        answers, info = ti84ce.execute(built, jobs)
        for answer in answers:
            if answer.reason or answer.calls[0].error:
                raise RuntimeError(f"a measurement program failed: {answer}")
            cycles.append(answer.calls[0].steps[0])
    return cycles, info


def fit(rows: list[tuple[int, int, int]], cycles: list[int]) -> tuple[list[float], float, float]:
    """(a, b, c, d), mean and worst relative error."""
    y = np.array(cycles, dtype=float)
    x = np.array([(1, *row) for row in rows], dtype=float)
    used = [k for k in range(4) if np.any(x[:, k])]
    while True:
        solved = np.linalg.lstsq(x[:, used] / y[:, None], np.ones(len(y)), rcond=None)[0]
        if solved.min() >= 0 or len(used) == 1:
            break
        del used[int(np.argmin(solved))]
    coefficients = np.zeros(4)
    coefficients[used] = solved
    error = np.abs(x @ coefficients - y) / y
    return [float(v) for v in coefficients], float(error.mean()), float(error.max())


def emulator_commit() -> str:
    """The commit of the CEmu checkout the emulator was built in, read from its .git folder."""
    for folder in emulator().resolve().parents:
        head = folder / ".git" / "HEAD"
        if head.is_file():
            text = head.read_text().strip()
            if not text.startswith("ref: "):
                return text
            ref = folder / ".git" / text[5:]
            return ref.read_text().strip() if ref.is_file() else text
    return "unknown"


def overhead_of_a_run(built) -> int:
    """What wgl_run costs beside its operations: whole run minus the steps, on a model of several operations."""
    from shapes import chain

    program, inputs = chain()
    data = program.to_bytes()
    # One emulator run each, so that the model lies at the same flash address both times: what a read from flash
    # costs depends on where it is, by more than the number looked for.
    steps, whole = (ti84ce.execute(built, [ti84ce.Job(data, (inputs,), flags)])[0][0].calls[0].cycles
                    for flags in (ti84ce.PROFILE, 0))
    return max(0, whole - steps)


def header(built, info: dict, run_overhead: int) -> str:
    inner = ("eZ80 assembly (runtime/ez80) for the dot products and requant, C for the rest"
             if built.kernels == "asm" else "portable C (runtime/kernels.c)")
    today = datetime.date.today().isoformat()
    return f'''# Written by targets/ti84ce/measure.py. Do not edit by hand.
title = "TI-84 Plus CE (eZ80, 48 MHz, 24-bit), emulated"
clock_hz = 48000000
ram_bytes = 60690          # heap and bss of a CE program: 0xD052C6 to 0xD13FD8
vram_bytes = 153600        # the screen's memory at 0xD40000, free only if the program does not draw
appvar_bytes = 65505       # data of one AppVar
archive_bytes = 3145728    # user archive flash
run_overhead_cycles = {run_overhead}   # wgl_run beside its operations
code_bytes = {built.code_bytes}         # the runtime's code and constants
program_bytes = {built.program_bytes}      # the harness program with the C library routines it pulls in

[sources]
clock_hz = "TI's published specification of the TI-84 Plus CE; boot.s sets the 48 MHz speed"
ram_bytes = "CEdev meta/makefile.mk: BSSHEAP_LOW and BSSHEAP_HIGH"
vram_bytes = "320 x 240 pixels of 2 bytes, the LCD buffer of the CE C toolchain"
appvar_bytes = "DESIGN.md section 12 (TI-OS limits a variable to under 64 KB)"
archive_bytes = "TI's published specification (3 MB of user archive); not checked here"
code_bytes = "objdump of the runtime's object files"

[provenance]
date = "{today}"
cedev = "{toolchain_version()}"
cemu = "{emulator_commit()}"
emulator_status = "{info['status'].removeprefix('OK status ')}"
flags = "{' '.join(f for f in ti84ce_flags() if f.startswith(('-O', '-D')))}"
kernels = "{inner}"
machine = "emulated revision M hardware, stub ROM, LCD memory traffic not modelled: a floor"
'''


def ti84ce_flags() -> tuple:
    from waggle.targets._ti84ce_build import FLAGS

    return FLAGS


def entry(op: Op, dtype: str, coefficients: list, mean: float, worst: float, n: int) -> str:
    a, b, c, d = coefficients
    return (f'\n[[op]]\nop = "{op.name}"\ndtype = "{dtype}"\na = {a:.1f}\nb = {b:.3f}\nc = {c:.3f}\nd = {d:.3f}\n'
            f"mean_error = {mean:.4f}\nmax_error = {worst:.4f}\nsamples = {n}\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--kernels", choices=ti84ce.KERNELS, default="asm")
    args = parser.parse_args()
    built, rng, entries, info = ti84ce.build(args.kernels), np.random.default_rng(args.seed), [], {}
    for op, dtype in KINDS:
        programs = [sample(op, dtype, rng) for _ in range(args.samples)]
        cycles, info = measure(programs, built)
        rows = [device.features(p, p.ops[0]) for p, _ in programs]
        coefficients, mean, worst = fit(rows, cycles)
        entries.append(entry(op, dtype, coefficients, mean, worst, len(cycles)))
        print(f"{op.name:<10} {dtype:<3} a={coefficients[0]:9.1f} b={coefficients[1]:9.2f} "
              f"c={coefficients[2]:8.2f} d={coefficients[3]:9.2f}  mean {mean:6.1%}  worst {worst:6.1%}")
    args.out.write_text(header(built, info, overhead_of_a_run(built)) + "".join(entries))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
