"""The search: proofs and counterexamples against brute force, certificates, sets of inputs, the command."""
from __future__ import annotations

import contextlib
import io
import itertools
import tempfile
import unittest
from pathlib import Path

import numpy as np

from opcases import I8, counter, single, w, x
from waggle import interp
from waggle.export.graph import RELU, DType, Op, Operation, Tensor, assemble
from waggle.prove import Box, Class, Never, Points, Range, Where, check, evaluate, prove
from waggle.prove.cli import main


def network(seed: int, classes: int = 3, argmax: bool = True):
    """2 -> 8 -> `classes` with random int8 weights."""
    rng = np.random.default_rng(seed)
    tensors = [Tensor(I8, (2,)), Tensor(I8, (8, 2), 1), Tensor(DType.I24, (8,), 1), Tensor(I8, (8,)),
               Tensor(I8, (classes, 8), 1), Tensor(DType.I24, (classes,), 1), Tensor(I8, (classes,))]
    values = {1: rng.integers(-127, 128, (8, 2)), 2: rng.integers(-2000, 2000, 8),
              4: rng.integers(-127, 128, (classes, 8)), 5: rng.integers(-2000, 2000, classes)}
    ops = [Operation(Op.LINEAR, (0, 1, 2), 3, flags=RELU, mult=1, shift=7),
           Operation(Op.LINEAR, (3, 4, 5), 6, mult=1, shift=8)]
    outputs = [6]
    if argmax:
        tensors.append(Tensor(DType.U8, (1,)))
        ops.append(Operation(Op.ARGMAX, (6,), 7))
        outputs = [7]
    return assemble(tensors, ops, [0], outputs, values)


def every_point(low: int, high: int) -> np.ndarray:
    return np.array(list(itertools.product(range(low, high + 1), repeat=2)))


def scores(program, points: np.ndarray) -> np.ndarray:
    """The class numbers of every point, from the interpreter."""
    machine = interp.Interpreter(program)
    seen: list[np.ndarray] = []
    for point in points:
        machine.run(point)
        seen.append(machine.read(program.ops[-1].inputs[0]))
    return np.stack(seen)


class Answers(unittest.TestCase):
    def test_against_brute_force(self) -> None:
        box, points = Box(-12, 12), every_point(-12, 12)
        statuses = []
        for seed in range(6):
            program = network(seed)
            values = scores(program, points)
            answers = values.argmax(1)
            for prop, holds in [(Class(int(answers[0])), answers == answers[0]), (Never(0), answers != 0),
                                (Never(2), answers != 2),
                                (Range(-127, 40), np.ones(len(points), bool))]:
                if isinstance(prop, Range):
                    outputs = evaluate(program, points)
                    holds = (outputs >= prop.lo).all(1) & (outputs <= prop.hi).all(1)
                with self.subTest(seed=seed, prop=prop):
                    verdict = prove(program, box, prop, enumerate_below=16)
                    statuses.append(verdict.status)
                    self.assertEqual(verdict.status, "proved" if holds.all() else "false")
                    if verdict.status == "false":
                        found = verdict.counterexample.inputs[0]
                        row = np.flatnonzero((points == found).all(1))[0]
                        self.assertFalse(holds[row])
                        self.assertEqual(interp.run(program, found).tolist(),
                                         verdict.counterexample.outputs[0].tolist())
                        self.assertIsNone(verdict.certificate)
                    else:
                        self.assertTrue(check(program, box, prop, verdict.certificate))
        self.assertEqual(set(statuses), {"proved", "false"})

    def test_range_and_where(self) -> None:
        program = network(1, argmax=False)
        values = evaluate(program, every_point(-8, 8))
        top = int(values.max())
        self.assertEqual(prove(program, Box(-8, 8), Range(-127, top)).status, "proved")
        verdict = prove(program, Box(-8, 8), Range(-127, top - 1))
        self.assertEqual(int(verdict.counterexample.outputs[0].max()), top)
        verdict = prove(program, Box(-8, 8), Where(lambda out: out.max(axis=1) <= top))
        self.assertEqual((verdict.status, verdict.certificate), ("proved", (("E",),)))

    def test_the_same_answer_every_time(self) -> None:
        program = network(3)
        for prop in (Never(1), Never(2), Class(0)):
            first, second = (prove(program, Box(-40, 40), prop, enumerate_below=8) for _ in range(2))
            self.assertEqual((first.status, first.certificate, first.points, first.nodes),
                             (second.status, second.certificate, second.points, second.nodes))
            if first.counterexample:
                np.testing.assert_array_equal(first.counterexample.inputs[0], second.counterexample.inputs[0])

    def test_a_budget_that_runs_out(self) -> None:
        program = network(0)
        anything = Where(lambda answers: np.ones(len(answers), bool))
        for budget in ({"nodes": 3}, {"seconds": 0.0}):
            verdict = prove(program, Box.all(program), anything, enumerate_below=4, **budget)
            self.assertEqual((verdict.status, verdict.certificate, verdict.counterexample),
                             ("unknown", None, None))

    def test_any_state(self) -> None:
        program = counter()
        self.assertEqual(prove(program, Box(0, 1), Range(0, 1)).status, "proved")
        verdict = prove(program, Box(0, 1), Range(-126, 127), state="any")
        self.assertEqual(verdict.status, "false")
        self.assertEqual(len(verdict.counterexample.state), 1)

    def test_all_inputs_of_an_embedding_stop_at_the_table(self) -> None:
        program = single("embed", Op.EMBED, [x(DType.U8, [0]), w(I8, [[1], [2]])], (I8, (1, 1)), [[0]]).program
        self.assertEqual(prove(program, Box.all(program), Range(1, 2)).status, "proved")
        with self.assertRaisesRegex(ValueError, "table"):
            prove(program, Box(0, 5), Range(1, 2))

    def test_questions_without_an_answer_are_refused(self) -> None:
        program = network(0)
        for bad in (Class(3), Never(-1), Range(0, 1, output=2)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                prove(program, Box(0, 1), bad)
        with self.assertRaises(ValueError):
            prove(program, Box(0, 1), Class(0), state="old")


def corner_trap(width: int = 24):
    """width inputs -> 2 classes. Class 0 wins at every point but one corner of [-1, 1]^width: there all inputs
    are -1 and class 1 wins. The centre never fails, and the box has 3^width points, far too many to run."""
    tensors = [Tensor(I8, (width,)), Tensor(I8, (2, width), 1), Tensor(DType.I24, (2,), 1), Tensor(I8, (2,)),
               Tensor(DType.U8, (1,))]
    weights = np.zeros((2, width), dtype=np.int64)
    weights[0] = 1
    values = {1: weights, 2: np.array([width - 2, 0])}
    ops = [Operation(Op.LINEAR, (0, 1, 2), 3, mult=1, shift=1), Operation(Op.ARGMAX, (3,), 4)]
    return assemble(tensors, ops, [0], [4], values)


class Limits(unittest.TestCase):
    def test_check_refuses_to_run_a_huge_box_point_by_point(self) -> None:
        from waggle.prove.domains import MOST_POINTS
        program = corner_trap(16)
        self.assertGreater(3 ** 16, MOST_POINTS)
        self.assertFalse(check(program, Box(-1, 1), Class(0), [("E",)]))

    def test_prove_never_writes_a_leaf_check_would_refuse(self) -> None:
        from waggle.prove.domains import MOST_POINTS
        with self.assertRaisesRegex(ValueError, "enumerate_below"):
            prove(network(0), Box(-3, 3), Class(0), enumerate_below=MOST_POINTS + 1)


class Corners(unittest.TestCase):
    def test_a_counterexample_in_a_corner_is_found_at_once(self) -> None:
        program = corner_trap()
        verdict = prove(program, Box(-1, 1), Class(0), seconds=20)
        self.assertEqual(verdict.status, "false")
        self.assertLessEqual(verdict.nodes, 2)
        self.assertEqual(verdict.counterexample.answer, 1)
        self.assertTrue(np.all(verdict.counterexample.inputs[0] == -1))

    def test_still_the_same_answer_every_time(self) -> None:
        program = network(3)
        first = prove(program, Box(-40, 40), Class(int(scores(program, np.zeros((1, 2)))[0].argmax())))
        again = prove(program, Box(-40, 40), Class(int(scores(program, np.zeros((1, 2)))[0].argmax())))
        self.assertEqual((first.status, first.points, first.nodes), (again.status, again.points, again.nodes))
        if first.counterexample is not None:
            self.assertTrue(np.array_equal(first.counterexample.inputs[0], again.counterexample.inputs[0]))


class Certificates(unittest.TestCase):
    def setUp(self) -> None:
        self.program, self.box, self.prop = network(3), Box(-60, 60), Never(2)
        verdict = prove(self.program, self.box, self.prop, enumerate_below=16)
        self.assertEqual(verdict.status, "proved")
        self.certificate = verdict.certificate
        self.assertIn(("E",), self.certificate)
        self.assertIn(("B",), self.certificate)

    def accepts(self, certificate: object, prop: object = None) -> bool:
        return check(self.program, self.box, prop or self.prop, certificate)

    def test_the_real_one(self) -> None:
        self.assertTrue(self.accepts(self.certificate))
        self.assertEqual(self.certificate[0][0], "S")

    def test_a_dropped_leaf(self) -> None:
        self.assertFalse(self.accepts(self.certificate[:-1]))
        self.assertFalse(self.accepts(self.certificate + (("B",),)))

    def test_a_bound_leaf_that_bounds_cannot_settle(self) -> None:
        self.assertFalse(self.accepts((("B",),)))
        anything = Where(lambda answers: np.ones(len(answers), bool))
        self.assertTrue(self.accepts((("E",),), anything))
        self.assertFalse(self.accepts((("B",),), anything))

    def test_a_wrong_cut(self) -> None:
        kind, place, number, cut = self.certificate[0]
        for wrong in (("S", place, number, 60), ("S", place, number, -61), ("S", place, 9, cut),
                      ("S", 4, number, cut), ("S", place), ("Q",)):
            with self.subTest(wrong=wrong):
                self.assertFalse(self.accepts((wrong,) + self.certificate[1:]))

    def test_an_enumerated_leaf_that_fails(self) -> None:
        self.assertFalse(self.accepts((("E",),), Range(0, 0)))


class Lists(unittest.TestCase):
    def test_flips(self) -> None:
        base = np.array([0, 5, 0, 5])
        points = Points.flips(base, 2, low=0, high=5)
        rows = points.arrays[0]
        self.assertEqual(len(rows), 1 + 4 + 6)
        self.assertEqual(rows[0].tolist(), base.tolist())
        self.assertEqual(sorted((rows != base).sum(axis=1).tolist()), [0] + [1] * 4 + [2] * 6)
        self.assertEqual(len({tuple(r) for r in rows.tolist()}), 11)
        with self.assertRaises(ValueError):
            Points.flips(np.array([0, 3]), 1, low=0, high=5)
        self.assertEqual(base.tolist(), [0, 5, 0, 5])

    def test_points_are_all_run(self) -> None:
        program = network(2)
        points = every_point(-6, 6)
        answers = evaluate(program, points)[:, 0]
        verdict = prove(program, Points(points), Class(int(answers[0])))
        if (answers == answers[0]).all():
            self.assertEqual(verdict.status, "proved")
        else:
            first = points[np.flatnonzero(answers != answers[0])[0]]
            self.assertEqual(verdict.counterexample.inputs[0].tolist(), first.tolist())
        anything = Where(lambda out: np.ones(len(out), bool))
        verdict = prove(program, Points(points), anything)
        self.assertEqual((verdict.status, verdict.points), ("proved", len(points)))
        self.assertTrue(check(program, Points(points), anything, verdict.certificate))
        with self.assertRaises(ValueError):
            prove(program, Points(points), anything, state="any")


class Command(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.model = str(self.folder / "m.wgl")
        network(0).save(self.model)
        self.rows = str(self.folder / "x.npy")
        np.save(self.rows, np.array([[0, 0], [100, -100]]))

    def run_command(self, *extra: str) -> tuple[int, str]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = main(["prove", self.model, *extra])
        return code, out.getvalue()

    def test_all_proved(self) -> None:
        code, text = self.run_command("--around", self.rows, "--eps", "0")
        self.assertEqual(code, 0, text)
        self.assertIn("2 proved, 0 refuted, 0 unknown", text)

    def test_flips(self) -> None:
        np.save(self.rows, np.array([100, -100]))
        code, text = self.run_command("--around", self.rows, "--flips", "0", "--low", "-100", "--high", "100")
        self.assertEqual(code, 0, text)
        self.assertIn("1 proved", text)

    def test_refuted_keeps_the_counterexamples(self) -> None:
        saved = str(self.folder / "cx.npy")
        code, text = self.run_command("--all", "--range", "0", "0")
        self.assertEqual(code, 1, text)
        code, text = self.run_command("--around", self.rows, "--flips", "1", "--low", "-100", "--high", "100")
        self.assertEqual(code, 2, text)
        code, text = self.run_command("--around", self.rows, "--eps", "127", "--class", "0", "--save", saved)
        self.assertEqual(code, 1, text)
        self.assertIn("counterexample", text)
        self.assertEqual(np.load(saved).shape[1:], (2,))

    def test_unknown(self) -> None:
        code, text = self.run_command("--all", "--never", "0", "--seconds", "0")
        self.assertEqual(code, 3, text)

    def test_wrong_questions(self) -> None:
        for extra in (("--all",), ("--all", "--eps", "1", "--never", "0"), ("--around", self.rows),
                      ("--around", str(self.folder / "none.npy"), "--eps", "1")):
            with self.subTest(extra=extra):
                self.assertEqual(self.run_command(*extra)[0], 2)


if __name__ == "__main__":
    unittest.main()
