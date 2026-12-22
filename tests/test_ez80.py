"""The runtime on the emulated eZ80 (24-bit int, 24-bit sums) against the Python interpreter and the host C build.

The build has the assembly kernels of runtime/ez80; --kernels c runs the portable C ones instead.
A larger run: python tests/test_ez80.py --programs 20000 [--size 1] [--seed 0] [--workers 8]
Needs WAGGLE_CEDEV and WAGGLE_CEMU; skipped without them.
"""

import argparse
import sys
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

from randprog import Generator  # noqa: E402
from runtime import host  # noqa: E402
from test_runtime_damage import damage  # noqa: E402
from waggle import interp  # noqa: E402
from waggle.export.checks import FormatError  # noqa: E402
from waggle.export.fileformat import encode  # noqa: E402
from waggle.export.graph import Op, Program, pack, unpack  # noqa: E402
from waggle.targets import ti84ce  # noqa: E402

SETTINGS = {"programs": 300, "size": 1, "seed": 0, "workers": 4, "kernels": "asm"}
CALLS = 3               # so that the state carries something over
BATCH_BYTES = 0xD000    # results of one emulator run (the harness has 0xDFD8)
# A program whose results alone are larger than this (only with --size above 1) is counted as skipped.
LIMIT = (1 << 22) - 1   # DESIGN.md, section 10


@dataclass
class Case:
    seed: int
    job: ti84ce.Job
    trace: list          # per call: the bytes each operation writes, from the Python interpreter
    outputs: list        # per call: the bytes of the program's outputs
    bounded: bool        # every sum stays within 22 bits, whatever the inputs
    reason: int = 0      # why Python refuses the program, if it does


def _numbers(program: Program, index: int) -> np.ndarray:
    t = program.tensors[index]
    return unpack(program.weights[t.offset:t.offset + t.nbytes], t.dtype, t.shape)


def _sum_bound(program: Program, op) -> int:
    """The largest sum the operation can form for any input (DESIGN.md, section 10); 0: it can't get near."""
    shapes = [program.tensors[i].shape for i in op.inputs]
    if op.code in (Op.LINEAR, Op.CONV2D, Op.DWCONV2D):
        weights = np.abs(_numbers(program, op.inputs[1]))
        rows = weights.reshape(len(weights), -1).sum(axis=1) * 128
        bias = np.abs(_numbers(program, op.inputs[2])) if len(op.inputs) > 2 else 0
        return int((rows + bias).max())
    if op.code == Op.EMBED_SUM:
        return shapes[0][0] * int(np.abs(_numbers(program, op.inputs[1])).max())
    if op.code == Op.AVGPOOL2D:
        return op.params[0] ** 2 * 128
    if op.code == Op.MATMUL:
        return shapes[0][1] * 128 * 128
    if op.code == Op.WSUM:
        return shapes[1][0] * 128 * 128
    return 0


def make_case(seed: int, size: int = 1) -> Case:
    generator = Generator(seed, size)
    program = generator.program()
    calls = [generator.inputs_for(program) for _ in range(CALLS)]
    packed = tuple(b"".join(pack(np.asarray(v), program.tensors[i].dtype) for i, v in zip(program.inputs, values))
                   for values in calls)
    bounded = all(_sum_bound(program, op) <= LIMIT for op in program.ops)
    job = ti84ce.Job(b"", packed, ti84ce.TRACE | ti84ce.OUTPUTS,
                     n_outputs=len(program.outputs))
    try:
        python, model, reason = interp.Interpreter(program), program.to_bytes(), 0
    except FormatError as error:    # a runtime that proves the sums refuses the program: the eZ80 has to agree
        python, model, reason = None, encode(program), int(error.reason)
    job = replace(job, model=model)
    if reason:
        return Case(seed, job, [], [], bounded, reason)
    traces, outputs = [], []
    for values in calls:
        seen: list = []
        python.run(*values, trace=lambda step, data: seen.append(data))
        traces.append(seen)
        outputs.append([python.tensor_bytes(i) for i in program.outputs])
    return Case(seed, job, traces, outputs, bounded)


def result_bytes(case: Case) -> int:
    per_call = 7 + sum(4 + len(b) for b in (case.trace[0] if case.trace else []))
    per_call += sum(4 + len(b) for b in (case.outputs[0] if case.outputs else []))
    return 1 + CALLS * per_call


def batches(cases: list) -> list:
    out, size = [[]], 0
    for case in cases:
        n = result_bytes(case)
        if size + n > BATCH_BYTES or len(out[-1]) >= 250:
            out.append([])
            size = 0
        out[-1].append(case)
        size += n
    return [group for group in out if group]


def difference(case: Case, answer) -> str:
    """Empty if the eZ80 did exactly what Python did."""
    if answer.reason != case.reason:
        return f"opened with reason {answer.reason}, expected {case.reason}"
    for number, (call, trace, outputs) in enumerate(zip(answer.calls, case.trace, case.outputs)):
        if call.error:
            return f"call {number}: error {call.error}"
        for step, (a, b) in enumerate(zip(trace, call.trace)):
            if a != b:
                return f"call {number}, operation {step}: Python {a.hex()[:80]}, eZ80 {b.hex()[:80]}"
        if len(trace) != len(call.trace) or outputs != call.outputs:
            return f"call {number}: {len(call.trace)} of {len(trace)} operations, or other outputs"
    return ""


def compare_programs(first: int, count: int, size: int, workers: int) -> dict:
    built = ti84ce.build(SETTINGS["kernels"])
    every = [make_case(seed, size) for seed in range(first, first + count)]
    cases = [case for case in every if result_bytes(case) <= BATCH_BYTES]
    groups = batches(cases)
    with ThreadPoolExecutor(workers) as pool:
        runs = list(pool.map(lambda g: ti84ce.execute(built, [c.job for c in g])[0], groups))
    totals = {"programs": count, "bounded": 0, "equal": 0, "unbounded": 0, "unbounded_differ": 0,
              "refused": 0, "skipped_too_large": count - len(cases), "runs": len(groups), "wrong": []}
    for group, answers in zip(groups, runs):
        for case, answer in zip(group, answers):
            found = difference(case, answer)
            totals["refused"] += case.reason != 0
            if case.bounded or case.reason:
                totals["bounded"] += 1
                totals["equal"] += not found
                if found:
                    totals["wrong"].append(f"seed {case.seed}: {found}")
            else:
                totals["unbounded"] += 1
                totals["unbounded_differ"] += bool(found)
    return totals


def host_reason(data: bytes) -> int:
    try:
        host.Model(data)
    except host.WaggleError as error:
        return error.reason
    return 0


@unittest.skipUnless(ti84ce.available(), f"no eZ80: {ti84ce.missing()}")
class OnTheEz80(unittest.TestCase):
    def test_random_programs_give_the_same_bytes(self) -> None:
        start = time.time()
        totals = compare_programs(SETTINGS["seed"], SETTINGS["programs"], SETTINGS["size"], SETTINGS["workers"])
        shown = {k: v for k, v in totals.items() if k != "wrong"}
        print(f"\neZ80: {shown}, {len(totals['wrong'])} wrong, {time.time() - start:.0f} s", file=sys.stderr)
        self.assertEqual(totals["wrong"][:10], [])
        if SETTINGS["size"] == 1:
            self.assertEqual(totals["skipped_too_large"], 0)
        # most programs have to be inside the bound, or the test says little
        self.assertGreater(totals["bounded"], totals["programs"] // 2)

    def test_damaged_files_are_refused_for_the_same_reason(self) -> None:
        rng = np.random.default_rng(3)
        originals = [Generator(seed).program().to_bytes() for seed in range(60)]
        files = [damage(originals[i % len(originals)], rng) for i in range(400)]
        files += [b"", b"WGL1", originals[0][:31]]
        jobs = [ti84ce.Job(f, (), ti84ce.OPEN_ONLY) for f in files]
        answers, _ = ti84ce.execute(ti84ce.build(), jobs)
        expected = [host_reason(f) for f in files]
        differ = [(i, e, a.reason) for i, (e, a) in enumerate(zip(expected, answers)) if e != a.reason]
        self.assertEqual(differ, [], "(file, reason on the host, reason on the eZ80)")
        self.assertGreaterEqual(len(set(expected)), 6)

    def test_run_gives_the_interpreters_bytes(self) -> None:
        generator = Generator(2)
        program = generator.program()
        values = generator.inputs_for(program)
        inputs = [pack(np.asarray(v), program.tensors[i].dtype) for i, v in zip(program.inputs, values)]
        twin = interp.Interpreter(program)
        twin.run(*values)
        model = program.to_bytes()
        result = ti84ce.run(model, inputs)
        self.assertEqual(result.error, 0)
        self.assertEqual(result.outputs, [twin.tensor_bytes(i) for i in program.outputs])
        self.assertGreater(result.cycles, 1000)
        with self.assertRaises(ValueError):
            ti84ce.run(model, inputs + [b"\0"])
        self.assertEqual(ti84ce.run(b"not a model at all, but long enough for a header", []).error, 2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name, value in SETTINGS.items():
        parser.add_argument(f"--{name}", type=type(value), default=value)
    chosen, rest = parser.parse_known_args()
    SETTINGS.update(vars(chosen))
    unittest.main(argv=sys.argv[:1] + rest)
