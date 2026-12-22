"""Fake quantization: formats, observers, straight-through gradients, prepare, calibrate, freeze."""
from __future__ import annotations

import copy
import unittest

import numpy as np

import waggle as wg
from waggle import nn
from waggle.quant import MovingMaxObserver, PercentileObserver, calibrate, freeze, prepare, quantize_weight


class FormatTest(unittest.TestCase):
    def setUp(self) -> None:
        self.w = np.random.default_rng(0).normal(0, 0.3, (20, 30)).astype(np.float32)

    def test_levels(self) -> None:
        for kind, top in (("int8", 127), ("int4", 7), ("ternary", 1)):
            q, scale = quantize_weight(self.w, kind)
            self.assertEqual(int(np.abs(q).max()), top, kind)
            self.assertGreater(scale, 0)

    def test_ternary_scale_is_a_good_one(self) -> None:
        q, scale = quantize_weight(self.w, "ternary")
        best = np.mean((q * scale - self.w) ** 2)
        for other in np.linspace(0.3, 2.0, 40) * scale:
            error = np.mean((np.clip(np.rint(self.w / other), -1, 1) * other - self.w) ** 2)
            self.assertLessEqual(best, error * 1.001)

    def test_zero_weight_and_unknown_kind(self) -> None:
        q, scale = quantize_weight(np.zeros((2, 2)), "ternary")
        self.assertEqual((int(np.abs(q).sum()), scale), (0, 1.0))
        with self.assertRaises(ValueError):
            quantize_weight(self.w, "int3")


class ObserverTest(unittest.TestCase):
    def test_moving_maximum(self) -> None:
        seen = MovingMaxObserver(momentum=0.5)
        seen.update(np.array([1.0, -2.0]))
        seen.update(np.array([4.0]))
        self.assertAlmostEqual(seen.amax, 3.0)
        self.assertAlmostEqual(seen.scale, 3.0 / 127)

    def test_percentile_ignores_the_outlier(self) -> None:
        seen = PercentileObserver(percentile=99.0)
        seen.update(np.concatenate([np.ones(999), [100.0]]))
        self.assertAlmostEqual(seen.amax, 1.0)


class PrepareTest(unittest.TestCase):
    def setUp(self) -> None:
        wg.manual_seed(0)
        self.model = nn.Sequential(nn.Linear(6, 8), nn.ReLU(), nn.Linear(8, 3))
        self.x = wg.Tensor(np.random.default_rng(0).uniform(-1, 1, (16, 6)))

    def test_returns_a_copy_and_leaves_the_original(self) -> None:
        before = self.model(self.x).numpy()
        small = prepare(self.model, weights="ternary")
        calibrate(small, [(self.x, None)])
        self.assertIsNot(small, self.model)
        np.testing.assert_array_equal(self.model(self.x).numpy(), before)
        self.assertNotIn("observe", vars(self.model[0]))
        self.assertEqual(len(np.unique(np.abs(small[0].weight_for_use().data))), 2)

    def test_hooks_follow_a_copy(self) -> None:
        small = prepare(self.model, weights="int4")
        twin = copy.deepcopy(small)
        twin[0].weight.data = twin[0].weight.data * 3
        np.testing.assert_allclose(twin[0].weight_for_use().data, 3 * small[0].weight_for_use().data, rtol=1e-5)

    def test_keep_stays_int8(self) -> None:
        small = prepare(self.model, weights="ternary", keep=["2"])
        self.assertGreater(len(np.unique(small[2].weight_for_use().data)), 3)
        with self.assertRaises(ValueError):
            prepare(self.model, keep=["nothing"])

    def test_gradients_pass_straight_through(self) -> None:
        small = prepare(self.model, weights="ternary")
        small(self.x).sum().backward()
        for name, parameter in small.named_parameters():
            self.assertGreater(float(np.abs(parameter.grad).sum()), 0, name)

    def test_freeze_stops_the_observers(self) -> None:
        small = freeze(calibrate(prepare(self.model), [(self.x, None)]))
        first = small(self.x * 0.5).numpy()
        small.train()
        small(self.x * 100.0)
        np.testing.assert_array_equal(small(self.x * 0.5).numpy(), first)

    def test_ids_are_not_quantized(self) -> None:
        model = nn.Sequential(nn.EmbeddingSum(40, 4), nn.Linear(4, 2))
        ids = wg.Tensor(np.arange(20).reshape(4, 5) % 40)
        small = calibrate(prepare(model), [(ids, None)])
        np.testing.assert_allclose(small(ids).data, model(ids).data, rtol=0.1, atol=0.05)


if __name__ == "__main__":
    unittest.main()
