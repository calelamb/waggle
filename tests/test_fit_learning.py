"""fit.learning: on-device learning settings chosen on the twin, which learns the device's bytes."""
from __future__ import annotations

import shutil
import unittest

import numpy as np

import waggle as wg
from waggle import data, fit, interp, nn
from waggle.export import Learn, compile, pack
from waggle.quant import calibrate, prepare
from waggle.tensor import Tensor

_CACHE: dict = {}


def small():
    """A 35 -> 16 -> 10 digits model, rounded to int8, trained once per process."""
    if "model" not in _CACHE:
        wg.manual_seed(0)
        train = data.digits(400)
        loader = data.DataLoader(train, 32, shuffle=True, seed=0)
        model = nn.Sequential(nn.Linear(35, 16), nn.ReLU(), nn.Linear(16, 10))
        opt = wg.optim.Adam(model.parameters(), lr=1e-2)
        for _ in range(4):
            for xb, yb in loader:
                loss = nn.functional.cross_entropy(model(xb), yb)
                opt.zero_grad()
                loss.backward()
                opt.step()
        _CACHE["model"] = calibrate(prepare(model, weights="int8"), loader).eval()
        _CACHE["example"] = Tensor(train.arrays[0][:1])
    return _CACHE["model"], _CACHE["example"]


def shifted(count: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Digits drawn one pixel to the right: a 'new hand' the model was not trained on."""
    x, y = data.digits(count, seed=seed).arrays
    pictures = x.reshape(-1, 7, 5)
    moved = np.zeros_like(pictures)
    moved[:, :, 1:] = pictures[:, :, :-1]
    return moved.reshape(len(x), -1), y


def search(**changes):
    model, example = small()
    settings = dict(layers=["0", "2"], new=shifted(60, 1), rehearse=data.digits(30, seed=2).arrays,
                    new_test=shifted(200, 3), keep_test=data.digits(200, seed=4).arrays,
                    rates=(0.05, 0.01), mixes=((1, 2), (1, 1)), passes=2)
    settings.update(changes)
    return fit.learning(model, example, **settings)


class Mix(unittest.TestCase):
    def test_rehearsed_examples_follow_every_few_new_ones(self) -> None:
        new = (np.arange(6)[:, None], np.arange(6))
        old = (np.arange(100, 103)[:, None], np.arange(100, 103))
        x, y = fit.mix(new, old, 1, 2)
        self.assertEqual(y.tolist(), [0, 1, 100, 2, 3, 101, 4, 5, 102])
        x, y = fit.mix(new, old, 2, 3)
        self.assertEqual(y.tolist(), [0, 1, 2, 100, 101, 3, 4, 5, 102, 100])

    def test_no_rehearsal(self) -> None:
        new = (np.arange(4)[:, None], np.arange(4))
        self.assertEqual(fit.mix(new, None, 0, 1)[1].tolist(), [0, 1, 2, 3])


class Learning(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.result = search()

    def test_one_row_per_rate_and_mix(self) -> None:
        self.assertEqual([(r.rate, r.mix) for r in self.result.rows],
                         [(0.05, (1, 2)), (0.05, (1, 1)), (0.01, (1, 2)), (0.01, (1, 1))])
        for r in self.result.rows:
            self.assertEqual(r.steps, 2 * len(fit.mix(shifted(60, 1), data.digits(30, seed=2).arrays, *r.mix)[1]))
            machine = interp.Interpreter(r.program)
            machine.learn_start()
            self.assertEqual(len(r.block), len(machine.learn_block()))

    def test_the_numbers_are_the_twins(self) -> None:
        r = self.result.rows[0]
        machine = interp.Interpreter(r.program)
        machine.learn_resume(r.block)
        x, y = shifted(200, 3)
        right = np.mean([machine.run(row).argmax() == label for row, label in zip(x, y)])
        self.assertAlmostEqual(r.new_after, float(right))

    def test_the_best_keeps_its_word(self) -> None:
        best = self.result.best
        self.assertIsNotNone(best)
        self.assertGreaterEqual(best.keep_after, best.keep_before - 0.03)
        kept = [r for r in self.result.rows if r.keep_after >= r.keep_before - 0.03]
        self.assertEqual(best.new_after, max(r.new_after for r in kept))
        self.assertIn(">", str(self.result).splitlines()[[r is best for r in self.result.rows].index(True) + 2])

    def test_nothing_may_be_lost_and_nothing_qualifies(self) -> None:
        strict = search(most_forgotten=-1.0, rates=(0.05,), mixes=((1, 2),))
        self.assertIsNone(strict.best)
        self.assertIn("no setting keeps", str(strict))

    def test_the_same_every_time(self) -> None:
        again = search()
        self.assertEqual([r.block for r in again.rows], [r.block for r in self.result.rows])

    @unittest.skipUnless(shutil.which("cc"), "no C compiler")
    def test_c_learns_the_same_bytes_from_the_same_stream(self) -> None:
        from waggle.runtime import host
        r = self.result.rows[-1]
        stream = fit.mix(shifted(60, 1), data.digits(30, seed=2).arrays, *r.mix)
        model = host.Model(r.program.to_bytes())
        model.learn_start()
        inp = r.program.tensors[r.program.inputs[0]]
        for _ in range(2):
            for x, label in zip(*stream):
                model.run(pack(interp.quantize_input(x, inp.dtype, inp.scale), inp.dtype))
                model.learn(int(label))
        self.assertEqual(model.learn_block(), r.block)


class Streams(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.one = search(rates=(0.05,), mixes=((1, 2),))
        cls.four = search(rates=(0.05,), mixes=((1, 2),), streams=4, seed=9)

    def test_the_block_is_from_the_samples_as_given(self) -> None:
        self.assertEqual(self.four.rows[0].block, self.one.rows[0].block)

    def test_each_row_is_judged_by_its_worst_stream(self) -> None:
        a, b = self.one.rows[0], self.four.rows[0]
        self.assertLessEqual(b.new_after, a.new_after)
        self.assertLessEqual(b.keep_after, a.keep_after)
        self.assertEqual(b.streams, 4)
        self.assertEqual(b.steps, a.steps)

    def test_resamples_are_seeded(self) -> None:
        again = search(rates=(0.05,), mixes=((1, 2),), streams=4, seed=9).rows[0]
        self.assertEqual((again.new_after, again.keep_after), (self.four.rows[0].new_after, self.four.rows[0].keep_after))

    def test_resample_keeps_the_count_and_draws_from_the_samples(self) -> None:
        x = np.arange(20)[:, None] * 10
        y = np.arange(20)
        rx, ry = fit.resample((x, y), np.random.default_rng(0))
        self.assertEqual(len(ry), 20)
        self.assertTrue(set(ry.tolist()) <= set(y.tolist()))
        self.assertEqual((rx[:, 0] // 10).tolist(), ry.tolist())
        self.assertNotEqual(ry.tolist(), y.tolist())


class Folds(unittest.TestCase):
    def test_folds_share_no_samples_and_cover_them_all(self) -> None:
        x, y = np.arange(10)[:, None] * 10, np.arange(10)
        parts = fit.folds((x, y), 3, np.random.default_rng(0))
        self.assertEqual(len(parts), 3)
        seen = [set(py.tolist()) for _, py in parts]
        self.assertEqual(set().union(*seen), set(range(10)))
        self.assertEqual(sum(len(a) for a in seen), 10)
        for px, py in parts:
            self.assertEqual(len(py), 10)                      # cycled to the full length
            self.assertEqual((px[:, 0] // 10).tolist(), py.tolist())

    def test_more_folds_than_samples_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "folds"):
            fit.folds((np.zeros((2, 1)), np.zeros(2)), 3, np.random.default_rng(0))


class PredictionBound(unittest.TestCase):
    def test_one_sided_95_percent_for_a_new_stream(self) -> None:
        losses = [0.01, 0.02, 0.03, 0.02]
        sd = np.std(losses, ddof=1)
        self.assertAlmostEqual(fit.prediction_bound(losses), 0.02 + 2.353 * sd * np.sqrt(1 + 1 / 4), places=6)

    def test_one_stream_has_no_spread_to_add(self) -> None:
        self.assertEqual(fit.prediction_bound([0.02]), 0.02)


class Passes(unittest.TestCase):
    def test_each_count_of_passes_is_a_row_from_one_run(self) -> None:
        both = search(rates=(0.05,), mixes=((1, 2),), passes=(1, 2))
        self.assertEqual([r.passes for r in both.rows], [1, 2])
        one = search(rates=(0.05,), mixes=((1, 2),), passes=1)
        self.assertEqual(both.rows[0].block, one.rows[0].block)
        self.assertEqual(both.rows[1].steps, 2 * both.rows[0].steps)


class Predict(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.result = search(rates=(0.05, 0.01), mixes=((1, 2),), folds=3, bound="predict")

    def test_rows_are_judged_by_the_bound_on_their_loss(self) -> None:
        for r in self.result.rows:
            self.assertEqual(r.streams, 4)
            self.assertGreaterEqual(r.forgets, r.keep_before - r.keep_after - 1e-12)
            self.assertEqual(r.keeps, r.forgets <= self.result.most_forgotten)

    def test_each_streams_loss_is_kept_the_given_one_first(self) -> None:
        for r in self.result.rows:
            self.assertEqual(len(r.losses), 4)
            self.assertAlmostEqual(max(r.losses), r.keep_before - r.keep_after)
        one = search(rates=(0.05,), mixes=((1, 2),)).rows[0]
        self.assertAlmostEqual(self.result.rows[0].losses[0], one.losses[0])

    def test_each_streams_gain_is_kept_the_given_one_first(self) -> None:
        for r in self.result.rows:
            self.assertEqual(len(r.gains), 4)
            self.assertAlmostEqual(min(r.gains), r.new_after - r.new_before)
            machine = interp.Interpreter(r.program)
            machine.learn_resume(r.block)
            x, y = shifted(200, 3)
            given = np.mean([machine.run(row).argmax() == label for row, label in zip(x, y)])
            self.assertAlmostEqual(r.gains[0], given - r.new_before)

    def test_worst_is_the_old_rule(self) -> None:
        for r in search(rates=(0.05,), mixes=((1, 2),)).rows:
            self.assertAlmostEqual(r.forgets, r.keep_before - r.keep_after)


class Pooled(unittest.TestCase):
    def test_a_rows_loss_as_given_plus_the_pooled_spread(self) -> None:
        result = search(rates=(0.05, 0.01), mixes=((1, 2),), folds=3, bound="pooled")
        rows = result.rows
        diffs = [loss - r.losses[0] for r in rows for loss in r.losses[1:]]
        spread = float(np.sqrt(np.mean(np.square(diffs))))
        for r in rows:
            self.assertAlmostEqual(r.forgets, r.losses[0] + 1.645 * spread)
            self.assertEqual(r.keeps, r.forgets <= result.most_forgotten)
            self.assertEqual(r.block, search(rates=(r.rate,), mixes=((1, 2),)).rows[0].block)

    def test_one_stream_has_nothing_to_pool(self) -> None:
        with self.assertRaisesRegex(ValueError, "pooled"):
            search(rates=(0.05,), mixes=((1, 2),), bound="pooled")


class Schedules(unittest.TestCase):
    def test_a_rate_per_pass_resumes_the_memory_in_each_passs_program(self) -> None:
        model, example = small()
        row = search(rates=((0.05, 0.01),), mixes=((1, 2),), passes=(1, 3)).rows
        self.assertEqual([r.passes for r in row], [1, 3])
        stream = fit.mix(shifted(60, 1), data.digits(30, seed=2).arrays, 1, 2)
        block = None
        for rate in (0.05, 0.01, 0.01):           # the last rate goes on
            program = compile(model, example, learn=Learn(["0", "2"], lr=rate))
            twin = interp.Interpreter(program)
            twin.learn_start() if block is None else twin.learn_resume(block)
            for x, label in zip(*stream):
                twin.run(x)
                twin.learn(int(label))
            block = twin.learn_block()
        self.assertEqual(row[1].block, block)
        self.assertEqual([p.learn[0].w_mult for p in row[1].programs],
                         [compile(model, example, learn=Learn(["0", "2"], lr=r)).learn[0].w_mult for r in (0.05, 0.01, 0.01)])
        self.assertIn("0.05>0.01", str(search(rates=((0.05, 0.01),), mixes=((1, 2),))))

    def test_a_one_rate_schedule_is_that_rate(self) -> None:
        a = search(rates=((0.05,),), mixes=((1, 2),)).rows[0]
        b = search(rates=(0.05,), mixes=((1, 2),)).rows[0]
        self.assertEqual(a.block, b.block)


class LeastGained(unittest.TestCase):
    def test_a_row_that_gains_too_little_is_not_kept(self) -> None:
        loose = search(rates=(0.05, 0.002), mixes=((1, 2),))
        gains = [r.new_after - r.new_before for r in loose.rows]
        cut = (min(gains) + max(gains)) / 2
        strict = search(rates=(0.05, 0.002), mixes=((1, 2),), least_gained=cut, most_forgotten=1.0)
        for r, gain in zip(strict.rows, gains):
            self.assertEqual(r.keeps, gain >= cut)
        self.assertIn("gain", str(search(rates=(0.002,), mixes=((1, 2),), least_gained=0.99)))


class GainAsGiven(unittest.TestCase):
    def test_the_hand_is_judged_and_ranked_on_the_samples_as_given(self) -> None:
        result = search(rates=(0.05, 0.01), mixes=((1, 2),), folds=3, bound="pooled", most_forgotten=1.0,
                        least_gained=0.0)
        for r in result.rows:
            self.assertGreater(r.gains[0], min(r.gains) - 1e-12)
        cut = sorted(r.gains[0] for r in result.rows)[1]
        strict = search(rates=(0.05, 0.01), mixes=((1, 2),), folds=3, bound="pooled", most_forgotten=1.0,
                        least_gained=cut)
        self.assertEqual([r.keeps for r in strict.rows], [r.gains[0] >= cut for r in result.rows])
        self.assertEqual(result.best.gains[0], max(r.gains[0] for r in result.rows))


class Refusals(unittest.TestCase):
    def test_bad_arguments(self) -> None:
        model, example = small()
        for changes, words in [({"rates": ()}, "rate"), ({"rates": (0.0,)}, "rate"), ({"rates": ((),)}, "rate"), ({"rates": ((0.05, 0.0),)}, "rate"), ({"mixes": ()}, "mix"),
                               ({"mixes": ((-1, 2),)}, "mix"), ({"passes": 0}, "passes"),
                               ({"layers": []}, "layer"), ({"streams": 0}, "streams"), ({"folds": -1}, "folds"), ({"bound": "best"}, "bound"), ({"least_gained": 1.5}, "least_gained"),
                               ({"passes": ()}, "passes"), ({"passes": (0, 2)}, "passes"), ({"new": (np.zeros((3, 35)), np.zeros(2))}, "new")]:
            with self.subTest(changes), self.assertRaisesRegex(ValueError, words):
                search(**changes)


if __name__ == "__main__":
    unittest.main()
