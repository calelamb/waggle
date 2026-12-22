"""waggle.fit: the search for the best model inside a budget (DESIGN.md, section 15)."""
from __future__ import annotations

import unittest
from unittest import mock

import numpy as np

import waggle as wg
from waggle import data, device, fit, interp, nn
from waggle.export import Learn
from waggle.export.learnblock import block_size
from waggle.export.lower_scale import ExportError


def build(config: dict) -> nn.Module:
    return nn.Sequential(nn.Linear(35, config["h"]), nn.ReLU(), nn.Linear(config["h"], 10))


TRAIN = data.digits(96)
TEST = tuple(data.digits(40, seed=1).arrays)


def loader() -> data.DataLoader:
    return data.DataLoader(TRAIN, 32, shuffle=True, seed=0)


def search(candidates: list, **changes: object) -> fit.Result:
    arguments = {"train": loader(), "test": TEST, "example": TEST[0][:1], "epochs": 1, "fine": 1, **changes}
    return fit.search(build, candidates, **arguments)


def row(accuracy: float | None, ms: float, file: int, fits: bool = True, **config: object) -> fit.Row:
    return fit.Row(config, accuracy, accuracy, ms, "measured", 100, file, fits, "" if fits else "too slow", 0.0, None)


class Grid(unittest.TestCase):
    def test_every_combination(self) -> None:
        configs = fit.grid(h=[8, 16], weights=["int8", "int4"])
        self.assertEqual(configs, [{"h": 8, "weights": "int8"}, {"h": 8, "weights": "int4"},
                                   {"h": 16, "weights": "int8"}, {"h": 16, "weights": "int4"}])

    def test_refuses_what_is_not_a_list_of_choices(self) -> None:
        for bad in ({"weights": "int8"}, {"h": []}, {}):
            with self.assertRaises(ValueError):
                fit.grid(**bad)


class BadInput(unittest.TestCase):
    def test_unknown_weights_stops_before_any_training(self) -> None:
        with mock.patch.object(fit, "_train") as train:
            with self.assertRaisesRegex(ValueError, "int2.*int8, int4, ternary|int8, int4, ternary.*int2"):
                search([{"h": 8}, {"h": 8, "weights": "int2"}])
        train.assert_not_called()

    def test_unknown_kept_layer_and_broken_build(self) -> None:
        with mock.patch.object(fit, "_train") as train:
            with self.assertRaisesRegex(ValueError, "head"):
                search([{"h": 8}, {"h": 8, "keep": ["head"]}])
            with self.assertRaisesRegex(ValueError, "'width': 8"):
                search([{"h": 8}, {"width": 8}])
        train.assert_not_called()

    def test_no_candidates_and_bad_budget(self) -> None:
        with self.assertRaisesRegex(ValueError, "no candidates"):
            search([])
        with self.assertRaisesRegex(ValueError, "ms"):
            fit.Budget(ms=0)

    def test_a_loader_that_can_be_read_once(self) -> None:
        with self.assertRaisesRegex(ValueError, "once"):
            search([{"h": 8}], train=iter(loader()))


class Budgets(unittest.TestCase):
    def test_over_budget_is_never_trained(self) -> None:
        with mock.patch.object(fit, "_train", wraps=fit._train) as train:
            result = search([{"h": 48}, {"h": 8}], budget=fit.Budget(file=1200))
        big, small = result.rows
        self.assertEqual(train.call_count, 2)  # float and fine-tuning of the small one only
        self.assertEqual((big.fits, big.accuracy, big.float_accuracy, big.program), (False, None, None, None))
        self.assertIn("file", big.reason)
        self.assertGreater(big.file, 1200)
        self.assertGreater(big.ms, 0)
        self.assertTrue(small.fits)
        self.assertIs(result.best, small)

    def test_nothing_fits(self) -> None:
        with mock.patch.object(fit, "_train") as train:
            result = search([{"h": 8}], budget=fit.Budget(ms=0.001, ram=1))
        train.assert_not_called()
        self.assertEqual((result.front, result.best), ((), None))
        self.assertIn("ms", result.rows[0].reason)
        self.assertIn("RAM", result.rows[0].reason)
        self.assertIn("nothing fits", str(result))

    def test_learn_memory_counts_as_ram(self) -> None:
        plain = search([{"h": 8}]).rows[0]
        limit = fit.Budget(ram=plain.ram + 10)
        self.assertTrue(search([{"h": 8}], budget=limit).rows[0].fits)
        learning = search([{"h": 8}], budget=limit, learn=Learn(["2"], lr=0.05)).rows[0]
        self.assertFalse(learning.fits)
        self.assertIn("RAM", learning.reason)
        program = search([{"h": 8}], learn=Learn(["2"], lr=0.05)).rows[0].program
        self.assertTrue(program.learn)
        report = device.report(program, extra_ram=block_size(program))
        self.assertEqual(learning.ram, report.ram_bytes)


class Measuring(unittest.TestCase):
    def test_accuracy_is_the_interpreters(self) -> None:
        for measured in search([{"h": 8, "weights": "ternary"}, {"h": 16}]).rows:
            machine = interp.Interpreter(measured.program)
            answers = [int(machine.run(x)[0]) for x in TEST[0]]
            self.assertEqual(measured.accuracy, float(np.mean(np.array(answers) == TEST[1])))
            report = device.report(measured.program)
            self.assertEqual((measured.ms, measured.ram, measured.file, measured.label),
                             (report.ms, report.ram_bytes, report.file_bytes, report.label))

    def test_order_of_candidates_does_not_matter(self) -> None:
        configs = fit.grid(h=[8, 12], weights=["int8", "int4"])
        wg.manual_seed(5)
        forward = search(configs)
        wg.manual_seed(77)
        backward = search(configs[::-1])
        for a, b in zip(forward.rows, backward.rows[::-1]):
            self.assertEqual((a.config, a.accuracy, a.float_accuracy), (b.config, b.accuracy, b.float_accuracy))
            self.assertEqual(a.program.to_bytes(), b.program.to_bytes())
        other = search(configs[:1], seed=1)
        self.assertNotEqual(other.rows[0].program.to_bytes(), forward.rows[0].program.to_bytes())

    def test_the_callers_objects_stay_as_they_were(self) -> None:
        model = build({"h": 8})
        before = {name: value.copy() for name, value in model.state_dict().items()}
        config = {"h": 8, "weights": "int4"}
        wg.manual_seed(3)
        expected = wg.generator().bit_generator.state
        fit.search(lambda _: model, [config], train=loader(), test=TEST, example=TEST[0][:1], epochs=1, fine=0)
        for name, value in model.state_dict().items():
            np.testing.assert_array_equal(value, before[name])
        self.assertEqual(config, {"h": 8, "weights": "int4"})
        self.assertEqual(wg.generator().bit_generator.state, expected)


class HeldOut(unittest.TestCase):
    HELD = tuple(data.digits(30, seed=2).arrays)

    def test_measured_on_the_twin_and_never_used_to_choose(self) -> None:
        configs = [{"h": 8}, {"h": 16, "weights": "int4"}]
        plain, held = search(configs), search(configs, holdout=self.HELD)
        for a, b in zip(plain.rows, held.rows):
            self.assertIsNone(a.holdout)
            self.assertEqual((a.accuracy, a.program.to_bytes()), (b.accuracy, b.program.to_bytes()))
            machine = interp.Interpreter(b.program)
            answers = [int(machine.run(x)[0]) for x in self.HELD[0]]
            self.assertEqual(b.holdout, float(np.mean(np.array(answers) == self.HELD[1])))
        self.assertEqual(plain.best.config, held.best.config)
        self.assertIn("held", str(held))
        self.assertNotIn("held", str(plain))

    def test_a_holdout_without_answers_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "holdout needs as many answers"):
            search([{"h": 8}], holdout=(self.HELD[0], self.HELD[1][:3]))


class CompileTrouble(unittest.TestCase):
    def test_untrained_compile_fails_then_the_candidate_is_trained_and_judged(self) -> None:
        real, calls = fit.compile_model, []

        def flaky(*args: object, **kwargs: object):
            calls.append(1)
            if len(calls) == 1:
                raise ExportError("a sum too large")
            return real(*args, **kwargs)

        with mock.patch.object(fit, "compile_model", flaky):
            found = search([{"h": 8}]).rows[0]
        self.assertTrue(found.fits)
        self.assertIsNotNone(found.accuracy)

    def test_never_compiles(self) -> None:
        with mock.patch.object(fit, "compile_model", side_effect=ExportError("a sum too large")):
            result = search([{"h": 8}])
        found = result.rows[0]
        self.assertFalse(found.fits)
        self.assertIn("a sum too large", found.reason)
        self.assertEqual((found.ms, found.ram, found.file, found.accuracy), (None, None, None, None))
        self.assertIn("a sum too large", str(result))


class FrontAndBest(unittest.TestCase):
    def test_front_keeps_what_nothing_beats(self) -> None:
        good = row(0.9, 10.0, 1000, a=1)
        fast = row(0.8, 5.0, 1000, a=2)
        small = row(0.8, 10.0, 500, a=3)
        beaten = row(0.8, 10.0, 1000, a=4)
        over = row(0.99, 1.0, 10, fits=False, a=5)
        untrained = row(None, 1.0, 10, a=6)
        self.assertEqual(fit.pareto_front([beaten, small, over, good, untrained, fast]), (good, fast, small))

    def test_equal_rows_both_stay(self) -> None:
        a, b = row(0.9, 10.0, 1000, a=1), row(0.9, 10.0, 1000, a=2)
        self.assertEqual(fit.pareto_front([b, a]), (a, b))

    def test_best_breaks_ties_by_time_then_size_then_config(self) -> None:
        slow = row(0.9, 10.0, 100, a=1)
        large = row(0.9, 5.0, 900, a=2)
        small = row(0.9, 5.0, 500, a=3)
        twin = row(0.9, 5.0, 500, a=4)
        self.assertIs(fit.best_of([slow, large, row(0.8, 1.0, 1, a=0)]), large)
        self.assertIs(fit.best_of([slow, large, small]), small)
        self.assertIs(fit.best_of([twin, small]), small)
        self.assertIsNone(fit.best_of([row(0.9, 1.0, 1, fits=False)]))


class Table(unittest.TestCase):
    def test_every_candidate_is_in_it(self) -> None:
        result = search([{"h": 48}, {"h": 8, "weights": "int4"}], budget=fit.Budget(file=1200))
        text = str(result)
        for wanted in ("h=48", "h=8 weights=int4", "file", "measured", "TI-84", "1200"):
            self.assertIn(wanted, text)


if __name__ == "__main__":
    unittest.main()
