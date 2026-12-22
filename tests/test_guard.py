"""Guarded learning (DESIGN.md, section 13): the C runtime and the Python twin accept the same batches and hold
the same learn memory after every call, and a refused or failed call changes nothing.

A larger run: python tests/test_guard.py --programs 1000 --calls 5
"""

import argparse
import ctypes
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from learncases import two_layers  # noqa: E402
from randprog import LearnableGenerator  # noqa: E402
from runtime import host  # noqa: E402
from test_learn import Pair, classes  # noqa: E402
from waggle import interp  # noqa: E402
from waggle.export.checks import FormatError  # noqa: E402
from waggle.export.graph import DType, Kind, LearnRecord, Op, Operation, Program, Tensor, assemble, pack  # noqa: E402
from waggle.export.learnblock import with_learned  # noqa: E402

SETTINGS = {"programs": 150, "calls": 5, "seed": 0}


def stored(program: Program, examples: list) -> bytes:
    """(input, target) pairs as wgl_learn_guarded reads them."""
    dtype = program.tensors[program.inputs[0]].dtype
    return b"".join(pack(np.asarray(x), dtype) + bytes([target]) for x, target in examples)


def guarded(program: Program, model: host.Model, twin: interp.Interpreter, batch: list, kept: list) -> tuple:
    """(accepted by C, accepted by Python)."""
    c = model.learn_guarded(stored(program, batch), stored(program, kept), len(batch), len(kept))
    return c, twin.learn_guarded([x for x, _ in batch], [t for _, t in batch],
                                 [x for x, _ in kept], [t for _, t in kept])


def score(program: Program, block: bytes, examples: list) -> int:
    """Right answers from a cleared memory, counted without learn_guarded."""
    twin = interp.Interpreter(program)
    twin.learn_resume(block)
    logits = program.ops[program.learn[-1].op].output
    right = 0
    for x, target in examples:
        twin.run(x)
        right += int(twin.read(logits).argmax()) == target
    return right


def embedding_program() -> Program:
    """tokens[3] -> EMBED_SUM (4 rows) -> LINEAR [2] that learns. A token of 4 or more fails while running."""
    tensors = [Tensor(DType.U8, (3,)), Tensor(DType.I8, (4, 5), Kind.WEIGHTS), Tensor(DType.I8, (5,)),
               Tensor(DType.I8, (2, 5), Kind.WEIGHTS), Tensor(DType.I24, (2,), Kind.WEIGHTS),
               Tensor(DType.I8, (2,)), Tensor(DType.U8, (256,), Kind.WEIGHTS)]
    values = {1: np.arange(20).reshape(4, 5) * 5 - 45, 3: np.arange(10).reshape(2, 5) * 7 - 30, 4: np.zeros(2),
              6: np.rint(255 * np.exp(-np.arange(256) / 20)).astype(int)}
    ops = [Operation(Op.EMBED_SUM, (0, 1), 2, 0, 2, 1), Operation(Op.LINEAR, (2, 3, 4), 5, 0, 8, 3)]
    return assemble(tensors, ops, [0], [5], values, learn=[LearnRecord(1, 6, 90, 6, 90, 6)])


class Equivalence(unittest.TestCase):
    def examples(self, generator, program, pair, rng, count: int, agree: float) -> list:
        """Random examples; with chance `agree` the target is what the model says now."""
        found, logits = [], program.ops[program.learn[-1].op].output
        probe = interp.Interpreter(program)
        probe.learn_resume(pair.twin.learn_block())
        for _ in range(count):
            x = generator.inputs_for(program)[0]
            probe.run(x)
            likely = int(probe.read(logits).argmax())
            other = int(rng.integers(min(classes(program), 256)))
            found.append((x, likely if rng.random() < agree and likely < 256 else other))
        return found

    def one(self, seed: int, generator: LearnableGenerator, program: Program, stats: dict) -> None:
        pair, rng = Pair(program), np.random.default_rng(seed)
        pair.model.learn_start()
        pair.twin.learn_start()
        for call in range(SETTINGS["calls"]):
            where = f"seed {seed}, call {call}"
            batch = self.examples(generator, program, pair, rng, int(rng.integers(0, 12)), 0.3)
            kept = self.examples(generator, program, pair, rng, int(rng.integers(0, 12)), 0.7)
            before = pair.twin.learn_block()
            c, python = guarded(program, pair.model, pair.twin, batch, kept)
            after = pair.twin.learn_block()
            self.assertEqual(c, python, where)
            self.assertEqual(pair.model.learn_block(), after, where)
            self.assertEqual(*pair.memory(), where)
            self.assertGreaterEqual(score(program, after, kept), score(program, before, kept), where)
            if not c:
                self.assertEqual(after, before, where)
            stats["accepted" if c else "refused"] += 1
            stats["changed"] += after != before

    def test_python_and_c_guard_the_same(self) -> None:
        stats = dict.fromkeys(("programs", "accepted", "refused", "changed", "stateful"), 0)
        seed = SETTINGS["seed"]
        while stats["programs"] < SETTINGS["programs"]:
            generator = LearnableGenerator(seed)
            program = generator.learnable()
            if len(program.inputs) == 1:
                self.one(seed, generator, program, stats)
                stats["programs"] += 1
                stats["stateful"] += program.state_size > 0
            seed += 1
        for key, value in stats.items():
            self.assertGreater(value, 0, key)
        if SETTINGS["programs"] != 150:
            print(f"\nguarded, {SETTINGS['calls']} calls each: {stats}")


class Cases(unittest.TestCase):
    def setUp(self) -> None:
        self.program = two_layers()
        rng = np.random.default_rng(2)
        self.xs = [rng.integers(-127, 128, size=4) for _ in range(30)]

    def pair(self, program: Program) -> tuple[host.Model, interp.Interpreter]:
        model, twin = host.Model(program.to_bytes()), interp.Interpreter(program)
        model.learn_start()
        twin.learn_start()
        return model, twin

    def says(self, program: Program, xs: list) -> list:
        """(x, what the fresh model says about x)."""
        twin = interp.Interpreter(program)
        return [(x, int(twin.run(x).argmax())) for x in xs]

    def refuses(self, call, reason: int) -> None:
        with self.assertRaises((host.WaggleError, FormatError)) as caught:
            call()
        self.assertEqual(caught.exception.reason, reason)

    def test_all_wrong_targets_are_refused(self) -> None:
        model, twin = self.pair(self.program)
        model.run(pack(self.xs[0], DType.I8))    # something to keep: steps and receipt are not 0
        model.learn(1)
        twin.run(self.xs[0])
        twin.learn(1)
        before = twin.learn_block()
        kept = self.says(with_learned(self.program, before), self.xs)
        wrong = [(x, 1 - target) for x, target in kept] * 5
        self.assertEqual(score(self.program, before, kept), len(kept))
        self.assertEqual(guarded(self.program, model, twin, wrong, kept), (False, False))
        self.assertEqual((model.learn_block(), twin.learn_block()), (before, before))
        self.refuses(lambda: model.learn(0), 13)    # the activations are stale
        self.refuses(lambda: twin.learn(0), 13)

    def test_an_accepted_batch_is_plain_learning(self) -> None:
        model, twin = self.pair(self.program)
        batch = self.says(self.program, self.xs)
        self.assertEqual(guarded(self.program, model, twin, batch, []), (True, True))
        plain = interp.Interpreter(self.program)
        plain.learn_start()
        for x, target in batch:
            plain.run(x)
            plain.learn(target)
        self.assertEqual((model.learn_block(), twin.learn_block()), (plain.learn_block(),) * 2)
        self.assertEqual(twin.steps, len(batch))

    def test_a_learning_reason_in_the_middle_restores_the_block(self) -> None:
        model, twin = self.pair(self.program)
        batch = [(self.xs[0], 0), (self.xs[1], 1), (self.xs[2], 7), (self.xs[3], 0)]
        before = twin.learn_block()
        self.refuses(lambda: model.learn_guarded(stored(self.program, batch), b"", 4, 0), 10)
        self.refuses(lambda: twin.learn_guarded([x for x, _ in batch], [t for _, t in batch], [], []), 10)
        self.assertEqual((model.learn_block(), twin.learn_block()), (before, before))

    def test_a_running_reason_in_the_middle(self) -> None:
        program = embedding_program()
        model, twin = self.pair(program)
        good = [(np.array([0, 1, 2]), 0), (np.array([3, 3, 1]), 1)]
        bad = [good[0], (np.array([0, 9, 0]), 1), good[1]]
        before = twin.learn_block()
        for batch, kept in ((bad, good), (good, bad)):
            self.refuses(lambda: model.learn_guarded(stored(program, batch), stored(program, kept),
                                                     len(batch), len(kept)), 10)
            with self.assertRaisesRegex(ValueError, "outside of a table"):
                twin.learn_guarded([x for x, _ in batch], [t for _, t in batch],
                                   [x for x, _ in kept], [t for _, t in kept])
            self.assertEqual((model.learn_block(), twin.learn_block()), (before, before))
        self.assertEqual(guarded(program, model, twin, good, good), (True, True))

    def test_calls_that_are_not_allowed(self) -> None:
        kept = stored(self.program, [(self.xs[0], 0)])
        model, twin = host.Model(self.program.to_bytes()), interp.Interpreter(self.program)
        self.refuses(lambda: model.learn_guarded(kept, kept, 1, 1), 13)    # not started
        self.refuses(lambda: twin.learn_guarded([], [], [], []), 13)
        model.learn_start()
        twin.learn_start()
        with self.assertRaisesRegex(ValueError, "bytes"):
            model.learn_guarded(kept, kept, 2, 1)
        with self.assertRaisesRegex(ValueError, "target"):
            twin.learn_guarded([self.xs[0]], [], [], [])
        with self.assertRaisesRegex(ValueError, "byte"):
            twin.learn_guarded([self.xs[0]], [300], [], [])
        with self.assertRaisesRegex(ValueError, "shape"):
            twin.learn_guarded([np.zeros(3, dtype=int)], [0], [], [])

    def test_a_missing_answer_pointer(self) -> None:
        model = host.Model(self.program.to_bytes())
        model.learn_start()
        spare = (ctypes.c_uint8 * model._learn_size())()
        self.assertEqual(model._lib.wgl_learn_guarded(model._model, None, 0, None, 0, spare, None), 13)

    def test_two_inputs_are_refused(self) -> None:
        tensors = list(self.program.tensors) + [Tensor(DType.I8, (4,))]
        program = two_layers(tensors=tensors, inputs=[0, 8])
        model, twin = self.pair(program)
        self.refuses(lambda: model.learn_guarded(b"", b"", 0, 0), 9)
        self.refuses(lambda: twin.learn_guarded([], [], [], []), 9)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name, value in SETTINGS.items():
        parser.add_argument(f"--{name}", type=int, default=value)
    chosen, rest = parser.parse_known_args()
    SETTINGS.update(vars(chosen))
    unittest.main(argv=sys.argv[:1] + rest)
