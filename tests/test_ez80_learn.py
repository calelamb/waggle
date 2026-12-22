"""On-device learning on the emulated eZ80 (wgl_learn and wgl_learn_guarded) against the Python twin: after every
step the learn memory, the receipt included, and the outputs have to be the same bytes.

A larger run: python tests/test_ez80_learn.py --programs 2000 [--steps 10] [--guards 100] [--calls 5]
                                             [--seed 0] [--workers 8] [--size 1] [--kernels c]
The runs need WAGGLE_CEDEV and WAGGLE_CEMU; they are skipped without them.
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

from learncases import two_layers  # noqa: E402
from randprog import LearnableGenerator  # noqa: E402
from waggle import interp  # noqa: E402
from waggle.export.checks import FormatError  # noqa: E402
from waggle.export.graph import (WIDE, DType, Kind, LearnRecord, Op, Operation, Program, Tensor,  # noqa: E402
                                 assemble, pack)
from waggle.export.learnblock import block_size, layout  # noqa: E402
from waggle.targets import ti84ce  # noqa: E402

SETTINGS = {"programs": 200, "steps": 10, "guards": 30, "calls": 5, "seed": 0, "workers": 4, "size": 1,
            "kernels": "asm"}
BATCH_BYTES = 0xD000    # results of one emulator run (the harness has 0xDFD8)
STEP_BYTES = 10         # reasons and cycles of one step
GUARD_BYTES = 10        # reason, accepted, cycles and the length of one guarded call


@dataclass
class Case:
    seed: int
    job: ti84ce.Job
    expected: list         # LEARN: per step (learn reason, outputs, block); GUARD: per call (accepted, block)
    result_bytes: int      # an upper bound of what the harness leaves
    stats: dict


def joined(program: Program, values: list) -> bytes:
    return b"".join(pack(np.asarray(v), program.tensors[i].dtype) for i, v in zip(program.inputs, values))


def classes(program: Program) -> int:
    return layout(program)[-1].out


def target_for(program: Program, rng: np.random.Generator) -> int:
    """Mostly any class, often one of the first two, now and then one that is not there."""
    how = rng.random()
    if how < 0.02 and classes(program) < 256:
        return 255
    return int(rng.integers(min(classes(program), 256 if how < 0.8 else 2)))


def learn_case(seed: int, steps: int, size: int = 1) -> Case:
    generator = LearnableGenerator(seed, size)
    program = generator.learnable()
    rng = np.random.default_rng(seed)
    twin = interp.Interpreter(program)
    twin.learn_start()
    examples, expected = [], []
    for _ in range(steps):
        values, target = generator.inputs_for(program), target_for(program, rng)
        examples.append((joined(program, values), target))
        twin.run(*values)
        outputs = tuple(twin.tensor_bytes(i) for i in program.outputs)
        reason = 0
        try:
            twin.learn(target)
        except FormatError as error:
            reason = int(error.reason)
        expected.append((reason, outputs, twin.learn_block()))
    block = block_size(program)
    each = STEP_BYTES + sum(4 + len(b) for b in expected[0][1])
    traced = 6 + block + steps * (each + 4 + block) <= BATCH_BYTES    # large learn memories: only the last block
    job = ti84ce.learn_job(program.to_bytes(), examples, outputs=True, trace=traced)
    stats = {"skipped rows": twin.skipped, "programs with skipped rows": int(twin.skipped > 0),
             "steps refused (target)": sum(r != 0 for r, _, _ in expected),
             f"programs with {len(program.learn)} layers": 1,
             "programs with wide logits": int(bool(program.ops[program.learn[-1].op].flags & WIDE)),
             "programs with state": int(program.state_size > 0), "programs traced": int(traced)}
    return Case(seed, job, expected, 6 + block + steps * (each + (4 + block if traced else 0)), stats)


def guard_examples(generator, program, twin, rng, count: int, agree: float) -> list:
    """(inputs, target) pairs; with chance `agree` the target is what the model says now."""
    probe = interp.Interpreter(program)
    probe.learn_resume(twin.learn_block())
    logits = program.ops[program.learn[-1].op].output
    found = []
    for _ in range(count):
        x = generator.inputs_for(program)[0]
        probe.run(x)
        likely = int(probe.read(logits).argmax())
        other = int(rng.integers(min(classes(program), 256)))
        found.append((x, likely if rng.random() < agree and likely < 256 else other))
    return found


def guard_case(seed: int, calls: int, size: int = 1) -> Case | None:
    """None if the program has more than one input, which wgl_learn_guarded refuses."""
    generator = LearnableGenerator(seed, size)
    program = generator.learnable()
    if len(program.inputs) != 1:
        return None
    rng = np.random.default_rng(seed)
    twin = interp.Interpreter(program)
    twin.learn_start()
    sent, expected = [], []
    stats = {"guarded calls": calls, "accepted": 0, "refused": 0, "calls that changed the block": 0}
    for _ in range(calls):
        batch = guard_examples(generator, program, twin, rng, int(rng.integers(0, 12)), 0.3)
        kept = guard_examples(generator, program, twin, rng, int(rng.integers(0, 12)), 0.7)
        before = twin.learn_block()
        accepted = twin.learn_guarded([x for x, _ in batch], [t for _, t in batch],
                                      [x for x, _ in kept], [t for _, t in kept])
        sent.append(tuple([(joined(program, [x]), t) for x, t in part] for part in (batch, kept)))
        expected.append((accepted, twin.learn_block()))
        stats["accepted" if accepted else "refused"] += 1
        stats["calls that changed the block"] += twin.learn_block() != before
    job = ti84ce.guard_job(program.to_bytes(), sent)
    return Case(seed, job, expected, 6 + calls * (GUARD_BYTES + block_size(program)), stats)


def batches(cases: list) -> list:
    out, size = [[]], 0
    for case in cases:
        if size + case.result_bytes > BATCH_BYTES or len(out[-1]) >= 200:
            out.append([])
            size = 0
        out[-1].append(case)
        size += case.result_bytes
    return [group for group in out if group]


def learn_difference(case: Case, answer) -> str:
    """Empty if the eZ80 learned exactly what Python learned."""
    if answer.reason or answer.start:
        return f"opened with reason {answer.reason}, learn_start {answer.start}"
    traced = bool(case.job.flags & ti84ce.TRACE)
    for number, (step, (reason, outputs, block)) in enumerate(zip(answer.steps, case.expected)):
        if step.run_error or step.learn_error != reason:
            return f"step {number}: run {step.run_error}, learn {step.learn_error}, expected learn {reason}"
        if step.outputs != outputs:
            return f"step {number}: other outputs"
        if traced and step.block != block:
            return f"step {number}: Python {block.hex()[:80]}, eZ80 {step.block.hex()[:80]}"
    if len(answer.steps) != len(case.expected) or answer.block != case.expected[-1][2]:
        return f"after {len(answer.steps)} of {len(case.expected)} steps: another learn memory"
    return ""


def guard_difference(case: Case, answer) -> str:
    if answer.reason or answer.start:
        return f"opened with reason {answer.reason}, learn_start {answer.start}"
    for number, (call, (accepted, block)) in enumerate(zip(answer.guards, case.expected)):
        if (call.error, call.accepted, call.block) != (0, accepted, block):
            return (f"call {number}: reason {call.error}, accepted {call.accepted} (Python {accepted}), "
                    f"same block {call.block == block}")
    return "" if len(answer.guards) == len(case.expected) else "calls are missing"


def compare(cases: list, difference, workers: int, kernels: str) -> dict:
    """Runs the cases on the emulator; counts, and one line for every case that differs."""
    built = ti84ce.build(kernels)
    large = [c for c in cases if c.result_bytes > BATCH_BYTES]
    groups = batches([c for c in cases if c.result_bytes <= BATCH_BYTES])
    with ThreadPoolExecutor(workers) as pool:
        runs = list(pool.map(lambda g: ti84ce.execute(built, [c.job for c in g])[0], groups))
    totals: dict = {"programs": len(cases) - len(large), "skipped too large": len(large),
                    "runs": len(groups), "wrong": []}
    for group, answers in zip(groups, runs):
        for case, answer in zip(group, answers):
            for name, value in case.stats.items():
                totals[name] = totals.get(name, 0) + value
            found = difference(case, answer)
            if found:
                totals["wrong"].append(f"seed {case.seed}: {found}")
    return totals


def report(name: str, totals: dict, start: float) -> None:
    shown = {k: v for k, v in totals.items() if k != "wrong"}
    print(f"\neZ80 {name}: {shown}, {len(totals['wrong'])} wrong, {time.time() - start:.0f} s", file=sys.stderr)


def one_head(inputs: int, outputs: int) -> Program:
    """One LINEAR that learns: its learn memory is 12 + 3 * inputs * outputs + 4 * outputs bytes."""
    tensors = [Tensor(DType.I8, (inputs,)), Tensor(DType.I8, (outputs, inputs), Kind.WEIGHTS),
               Tensor(DType.I24, (outputs,), Kind.WEIGHTS), Tensor(DType.I8, (outputs,)),
               Tensor(DType.U8, (256,), Kind.WEIGHTS)]
    values = {1: np.ones((outputs, inputs)), 2: np.zeros(outputs), 4: np.full(256, 1)}
    return assemble(tensors, [Operation(Op.LINEAR, (0, 1, 2), 3, 0, 8, 3)], [0], [3], values,
                    learn=[LearnRecord(0, 4, 90, 8, 90, 6)])


class Jobs(unittest.TestCase):
    """What the Python side refuses before anything is built."""

    def test_examples_that_do_not_fit_the_model(self) -> None:
        model = two_layers().to_bytes()
        with self.assertRaisesRegex(ValueError, "4 bytes"):
            ti84ce.learn_job(model, [(b"\0" * 3, 0)])
        with self.assertRaisesRegex(ValueError, "one byte"):
            ti84ce.learn_job(model, [(b"\0" * 4, 256)])
        with self.assertRaisesRegex(ValueError, "4 bytes"):
            ti84ce.guard_job(model, [([], [(b"\0" * 5, 0)])])

    def test_the_bytes_of_a_job(self) -> None:
        model = two_layers().to_bytes()
        job = ti84ce.learn_job(model, [(b"abcd", 1), (b"efgh", 0)])
        self.assertEqual((job.calls, job.examples), ((b"abcd\1efgh\0",), 2))
        job = ti84ce.guard_job(model, [([(b"abcd", 1)], [])])
        self.assertEqual((job.calls, job.examples), ((b"\1\0\0\0abcd\1",), 1))


@unittest.skipUnless(ti84ce.available(), f"no eZ80: {ti84ce.missing()}")
class LearningOnTheEz80(unittest.TestCase):
    def test_random_programs_learn_the_same_bytes(self) -> None:
        start = time.time()
        seeds = range(SETTINGS["seed"], SETTINGS["seed"] + SETTINGS["programs"])
        cases = [learn_case(seed, SETTINGS["steps"], SETTINGS["size"]) for seed in seeds]
        totals = compare(cases, learn_difference, SETTINGS["workers"], SETTINGS["kernels"])
        totals["steps"] = totals["programs"] * SETTINGS["steps"]
        report("learning", totals, start)
        self.assertEqual(totals["wrong"][:10], [])
        if SETTINGS["size"] == 1:
            self.assertEqual(totals["skipped too large"], 0)
        for name in ("skipped rows", "programs with 1 layers", "programs with 2 layers", "programs with 3 layers",
                     "programs with wide logits", "programs traced"):
            self.assertGreater(totals.get(name, 0), 0, name)

    def test_guarded_calls_give_the_same_answer_and_bytes(self) -> None:
        start = time.time()
        cases, seed = [], SETTINGS["seed"]
        while len(cases) < SETTINGS["guards"]:
            case = guard_case(seed, SETTINGS["calls"], SETTINGS["size"])
            cases += [case] if case else []
            seed += 1
        totals = compare(cases, guard_difference, SETTINGS["workers"], SETTINGS["kernels"])
        report("guarded", totals, start)
        self.assertEqual(totals["wrong"][:10], [])
        for name in ("accepted", "refused", "calls that changed the block"):
            self.assertGreater(totals.get(name, 0), 0, name)

    def test_learn_and_learn_guarded(self) -> None:
        program = two_layers()
        x = np.array([100, -128, 50, 7])
        pair = (pack(x, DType.I8), 1)
        twin = interp.Interpreter(program)
        twin.learn_start()
        twin.run(x)
        twin.learn(1)
        result = ti84ce.learn(program.to_bytes(), [pair])
        self.assertEqual((result.error, result.block), (0, twin.learn_block()))
        self.assertGreater(result.steps[0].learn_cycles, 1000)
        guarded = ti84ce.learn_guarded(program.to_bytes(), [([pair], [])])
        self.assertEqual([(c.error, c.accepted, c.block) for c in guarded.calls], [(0, True, twin.learn_block())])

    def test_what_is_refused(self) -> None:
        program = two_layers()
        without = replace(program, learn=())
        self.assertEqual(ti84ce.learn(without.to_bytes(), [(b"\0" * 4, 0)]).error, 13)
        self.assertEqual(ti84ce.learn_guarded(without.to_bytes(), [([], [])]).error, 13)
        self.assertEqual(ti84ce.learn(b"not a model at all, but long enough for a header", []).error, 2)
        jobs = [ti84ce.Job(program.to_bytes(), (b"\0" * 6,), ti84ce.LEARN, examples=1),
                ti84ce.Job(program.to_bytes(), (b"\1\0\0\0",), ti84ce.GUARD, examples=1),
                ti84ce.Job(program.to_bytes(), (b"\0" * 5,), ti84ce.LEARN, examples=1)]
        answers, _ = ti84ce.execute(ti84ce.build(), jobs)
        self.assertEqual([a.reason for a in answers], [ti84ce.BAD_JOB, ti84ce.BAD_JOB, 0])

    def test_the_limits_of_the_harness_on_learn_memory(self) -> None:
        """A learn memory has to come back in the results; the arena holds it, and twice for guarded calls."""
        fits = one_head(256, 70)                  # 54 KB: comes back
        twin = interp.Interpreter(fits)
        twin.learn_start()
        self.assertEqual(ti84ce.learn(fits.to_bytes(), []).block, twin.learn_block())
        with self.assertRaisesRegex(ti84ce.TargetError, "results did not fit"):
            ti84ce.learn(one_head(256, 80).to_bytes(), [])                      # 62 KB
        with self.assertRaisesRegex(ti84ce.TargetError, "more than the harness has"):
            ti84ce.learn(one_head(256, 220).to_bytes(), [])                     # 170 KB
        with self.assertRaisesRegex(ti84ce.TargetError, "more than the harness has"):
            ti84ce.learn_guarded(one_head(256, 110).to_bytes(), [([], [])])     # 85 KB, twice


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name, value in SETTINGS.items():
        parser.add_argument(f"--{name}", type=type(value), default=value)
    chosen, rest = parser.parse_known_args()
    SETTINGS.update(vars(chosen))
    unittest.main(argv=sys.argv[:1] + rest)
