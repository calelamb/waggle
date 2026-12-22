"""What learning and opening a file cost on the emulated eZ80 (LAB.md, W-006, W-007 and W-008).

    python experiments/ez80_learning_and_open.py

Needs WAGGLE_CEDEV and WAGGLE_CEMU. Cycles are those of the emulated processor at 48 MHz with a stub boot ROM;
the screen's memory traffic is not modelled, so every time is a floor.

Learning: the model of examples/04_learning_on_device.py (35 -> 64 -> 10, int8) sees its whole stream on the
eZ80, with both layers learning and with the last one only; the learn memory afterwards has to be the twin's.
Opening: wgl_open as a whole, and its CRC-32 and section-10 proof called on their own
(targets/ti84ce/harness/open_main.c).
"""
from __future__ import annotations

import runpy
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "examples")]

import _common as common  # noqa: E402
import waggle as wg  # noqa: E402
from waggle import data, interp, nn  # noqa: E402
from waggle.export import Learn, compile, pack  # noqa: E402
from waggle.export.graph import DType, Kind, Op, Operation, Program, Tensor, assemble  # noqa: E402
from waggle.quant import calibrate, prepare  # noqa: E402
from waggle.targets import ti84ce  # noqa: E402
from waggle.targets._ti84ce_jobs import execute_raw  # noqa: E402
from waggle.tensor import Tensor as Float  # noqa: E402

# The rate the cards up to W-028 were measured with; example 04 now uses 0.01 (W-029).
RATE_THEN = 0.05

CLOCK = 48_000_000
TERMS = 256                      # inputs of the LINEAR whose weights fill the files that are opened
PROFILED = 100                   # forward passes behind the cost of one LINEAR
OPEN_RESULT = struct.Struct("<BBBIII")
EXAMPLE = runpy.run_path(str(ROOT / "examples" / "04_learning_on_device.py"))


def ms(cycles: float) -> str:
    return f"{cycles / CLOCK * 1000:.2f} ms"


def example_04():
    """The model, training data and stream of the example, made as its main() makes them."""
    wg.manual_seed(0)
    train = data.digits(2000)
    loader = data.DataLoader(train, 32, shuffle=True, seed=0)
    model = nn.Sequential(nn.Linear(35, 64), nn.ReLU(), nn.Linear(64, 10))
    common.fit(model, loader, nn.functional.cross_entropy, 6, 1e-2)
    small = calibrate(prepare(model, weights="int8"), loader).eval()
    mine = EXAMPLE["handwritten"](200, seed=1)
    stream = EXAMPLE["with_rehearsal"](mine, data.digits(100, seed=4).arrays)

    def program(layers: list) -> Program:
        return compile(small, Float(train.arrays[0][:1]), learn=Learn(layers, lr=RATE_THEN))

    return program, stream


def on_the_ez80(program: Program, stream: tuple) -> None:
    """Every example of every pass, learned on the eZ80 and on the twin; prints the cycles."""
    inp = program.tensors[program.inputs[0]]
    examples, twin = [], interp.Interpreter(program)
    twin.learn_start()
    for x, label in [pair for _ in range(EXAMPLE["PASSES"]) for pair in zip(*stream)]:
        examples.append((pack(interp.quantize_input(x, inp.dtype, inp.scale), inp.dtype), int(label)))
        twin.run(x)
        twin.learn(int(label))
    result = ti84ce.learn(program.to_bytes(), examples)
    if result.error or any(s.run_error or s.learn_error for s in result.steps) or result.block != twin.learn_block():
        raise SystemExit("the eZ80 and the Python twin differ")
    learn = np.array([s.learn_cycles for s in result.steps])
    run = np.array([s.run_cycles for s in result.steps])
    test = EXAMPLE["handwritten"](500, seed=2)
    print(f"  {len(examples)} steps, the same {len(result.block)} bytes of learn memory as the twin, "
          f"{twin.skipped} rows skipped")
    print(f"  accuracy on the new hand: {EXAMPLE['accuracy'](program, None, *test):.3f} -> "
          f"{EXAMPLE['accuracy'](program, result.block, *test):.3f}")
    print(f"  wgl_learn: mean {learn.mean():,.0f} cycles ({ms(learn.mean())}), "
          f"min {learn.min():,}, max {learn.max():,}")
    print(f"  wgl_run:   mean {run.mean():,.0f} cycles ({ms(run.mean())})")
    print(f"  the whole stream: {(learn.sum() + run.sum()) / CLOCK:.1f} s")
    head = forward_of_the_head(program, [inputs for inputs, _ in examples[:PROFILED]])
    print(f"  forward of the 64 -> 10 LINEAR alone: {head:,.0f} cycles ({ms(head)}); "
          f"wgl_learn is {learn.mean() / head:.2f} times that")


def forward_of_the_head(program: Program, inputs: list) -> float:
    job = ti84ce.Job(program.to_bytes(), tuple(inputs), ti84ce.PROFILE)
    (answer,), _ = ti84ce.execute(ti84ce.build(), [job])
    place = program.learn[-1].op
    return float(np.mean([call.steps[place] for call in answer.calls]))


def filled(dtype: DType, kilobytes: int) -> Program:
    """One LINEAR with that many KB of weights of the dtype, random and as large as the dtype allows."""
    top, per_byte = {DType.I8: (127, 1), DType.I4: (7, 2), DType.T2: (1, 4)}[dtype]
    outputs = kilobytes * 1024 * per_byte // TERMS
    rng = np.random.default_rng(kilobytes)
    tensors = [Tensor(DType.I8, (TERMS,)), Tensor(dtype, (outputs, TERMS), Kind.WEIGHTS),
               Tensor(DType.I24, (outputs,), Kind.WEIGHTS), Tensor(DType.I8, (outputs,))]
    values = {1: rng.integers(-top, top + 1, size=(outputs, TERMS)), 2: np.zeros(outputs)}
    return assemble(tensors, [Operation(Op.LINEAR, (0, 1, 2), 3, 0, 14, 1)], [0], [3], values)


def open_costs(files: list) -> list:
    """(open, CRC, proof) cycles of every file."""
    blob = struct.pack("<H", len(files)) + b"".join(struct.pack("<I", len(f)) + f for f in files)
    out, _ = execute_raw(ti84ce.build(harness="open_main.c"), blob)
    found = []
    for i, file in enumerate(files):
        reason, crc_ok, proved, whole, crc, proof = OPEN_RESULT.unpack_from(out, i * OPEN_RESULT.size)
        if reason or not crc_ok or not proved:
            raise SystemExit(f"file {i} of {len(file)} bytes: reason {reason}, CRC {crc_ok}, proof {proved}")
        found.append((whole, crc, proof))
    return found


def print_open_costs(named: list) -> None:
    print(f"\n{'model':28}{'file bytes':>11}{'wgl_open':>15}{'ms':>10}{'CRC-32':>15}{'proof':>15}{'rest':>11}"
          f"{'CRC/proof':>11}")
    files = [program.to_bytes() for _, program in named]
    for (name, _), file, (whole, crc, proof) in zip(named, files, open_costs(files)):
        print(f"{name:28}{len(file):>11,}{whole:>15,}{whole / CLOCK * 1000:>10.1f}{crc:>15,}{proof:>15,}"
              f"{whole - crc - proof:>11,}{crc / max(1, proof):>11.2f}")


def main() -> None:
    reason = ti84ce.missing()
    if reason:
        raise SystemExit(f"no eZ80: {reason}")
    program, stream = example_04()
    for title, layers in (("both layers learning", ["0", "2"]), ("the last layer only", ["2"])):
        print(f"\nexample 04, {title}")
        on_the_ez80(program(layers), stream)
    named = [(f"LINEAR {dtype.name}, {kb} KB", filled(dtype, kb))
             for dtype in (DType.I8, DType.I4, DType.T2) for kb in (1, 10, 50, 100)]
    print_open_costs(named + [("example 04 (learns)", program(["0", "2"]))])
    print(f"\nmeasured on {common.machine()}, emulated eZ80")


if __name__ == "__main__":
    main()
