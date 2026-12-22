import unittest

import numpy as np

import waggle as wg
from waggle import data, nn, optim
from waggle.tensor import Tensor


def accuracy(model: nn.Module, dataset: data.TensorDataset) -> float:
    x, y = dataset.arrays
    model.eval()
    with wg.no_grad():
        hits = model(Tensor(x)).argmax(-1) == y
    model.train()
    return float(hits.mean())


def fit(model: nn.Module, opt: optim.Optimizer, dataset: data.TensorDataset, epochs: int, batch: int = 32) -> None:
    loader = data.DataLoader(dataset, batch_size=batch, shuffle=True, seed=0)
    for _ in range(epochs):
        for x, y in loader:
            loss = nn.functional.cross_entropy(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()


class UpdateRuleTest(unittest.TestCase):
    def parameter(self) -> nn.Parameter:
        p = nn.Parameter([2.0])
        p.grad = np.array([0.5], dtype=np.float32)
        return p

    def test_sgd_momentum_and_decay(self) -> None:
        p = self.parameter()
        opt = optim.SGD([p], lr=0.1, momentum=0.9, weight_decay=0.1)
        opt.step()
        self.assertAlmostEqual(float(p.data[0]), 2.0 - 0.1 * 0.7, places=6)
        before = float(p.data[0])
        opt.step()
        velocity = 0.9 * 0.7 + 0.5 + 0.1 * before
        self.assertAlmostEqual(float(p.data[0]), before - 0.1 * velocity, places=6)
        self.assertEqual(p.data.dtype, np.float32)

    def test_adam_first_step_is_lr(self) -> None:
        p = self.parameter()
        optim.Adam([p], lr=0.1).step()
        self.assertAlmostEqual(float(p.data[0]), 1.9, places=5)

    def test_adamw_decay_is_separate(self) -> None:
        p = self.parameter()
        optim.AdamW([p], lr=0.1, weight_decay=0.5).step()
        self.assertAlmostEqual(float(p.data[0]), 2.0 - 0.1 * 0.5 * 2.0 - 0.1, places=5)

    def test_no_gradient_no_change(self) -> None:
        p = nn.Parameter([1.0])
        optim.Adam([p], weight_decay=0.1).step()
        self.assertEqual(float(p.data[0]), 1.0)

    def test_zero_grad(self) -> None:
        p = self.parameter()
        optim.SGD([p], lr=0.1).zero_grad()
        self.assertIsNone(p.grad)

    def test_bad_settings(self) -> None:
        with self.assertRaisesRegex(ValueError, "no parameters"):
            optim.SGD([], lr=0.1)
        for make in (lambda p: optim.SGD(p, lr=-1), lambda p: optim.Adam(p, betas=(1.0, 0.9)),
                     lambda p: optim.Mezo(p, eps=0.0)):
            with self.assertRaises(ValueError):
                make([self.parameter()])

    def test_schedules(self) -> None:
        opt = optim.SGD([self.parameter()], lr=1.0)
        schedule = optim.StepLR(opt, step_size=2, gamma=0.1)
        seen = []
        for _ in range(4):
            schedule.step()
            seen.append(round(opt.lr, 6))
        self.assertEqual(seen, [1.0, 0.1, 0.1, 0.01])
        opt = optim.SGD([self.parameter()], lr=1.0)
        schedule = optim.CosineLR(opt, total_steps=4, min_lr=0.2)
        seen = []
        for _ in range(6):
            schedule.step()
            seen.append(opt.lr)
        np.testing.assert_allclose(seen[1::2], [0.6, 0.2, 0.2])

    def test_clip_grad_norm(self) -> None:
        a, b = self.parameter(), self.parameter()
        a.grad, b.grad = np.array([3.0], np.float32), np.array([4.0], np.float32)
        self.assertAlmostEqual(optim.clip_grad_norm([a, b], 1.0), 5.0, places=5)
        np.testing.assert_allclose([a.grad[0], b.grad[0]], [0.6, 0.8], rtol=1e-5)
        optim.clip_grad_norm([a, b], 10.0)
        np.testing.assert_allclose([a.grad[0], b.grad[0]], [0.6, 0.8], rtol=1e-5)


class MezoTest(unittest.TestCase):
    def test_two_losses_no_backward_and_repeatable(self) -> None:
        results = []
        for _ in range(2):
            p = nn.Parameter([1.0, -2.0, 3.0])
            opt = optim.Mezo([p], lr=0.05, eps=1e-3, seed=4)
            calls = []

            def closure() -> Tensor:
                calls.append(wg.is_grad_enabled())
                return (p * p).sum()

            for _ in range(3):
                opt.step(closure)
            self.assertEqual(calls, [False] * 6)
            self.assertIsNone(p.grad)
            results.append(p.numpy())
        np.testing.assert_array_equal(results[0], results[1])

    def test_step_is_the_two_point_estimate(self) -> None:
        p = nn.Parameter([3.0])
        loss = optim.Mezo([p], lr=0.1, eps=1e-2).step(lambda: (p * p).sum())
        self.assertAlmostEqual(float(p.data[0]), 3.0 - 0.1 * 6.0, places=3)
        self.assertAlmostEqual(loss, 9.0001, places=3)

    def test_failed_closure_leaves_weights_alone(self) -> None:
        p = nn.Parameter([3.0, 4.0])
        opt = optim.Mezo([p], lr=0.1)
        with self.assertRaises(FloatingPointError):
            opt.step(lambda: float("nan"))
        np.testing.assert_allclose(p.data, [3.0, 4.0], rtol=1e-6)

        def broken() -> float:
            raise KeyError("boom")

        with self.assertRaises(KeyError):
            opt.step(broken)
        np.testing.assert_allclose(p.data, [3.0, 4.0], rtol=1e-6)

    def test_dropout_sees_the_same_mask_twice(self) -> None:
        drop = nn.Dropout(0.5)
        p = nn.Parameter(np.ones(64))
        seen: list[np.ndarray] = []

        def closure() -> Tensor:
            out = drop(p)
            seen.append(out.data != 0)
            return out.sum()

        optim.Mezo([p], lr=0.0).step(closure)
        np.testing.assert_array_equal(seen[0], seen[1])

    def test_learns_digits_without_backward(self) -> None:
        """Unshifted digits: with shifts, a linear model is weak with any optimizer."""
        wg.manual_seed(0)
        train = data.digits(400, shift=0, seed=1)
        model = nn.Linear(35, 10)
        opt = optim.Mezo(model.parameters(), lr=0.1)
        loader = data.DataLoader(train, batch_size=64, shuffle=True, seed=0)
        for _ in range(60):
            for x, y in loader:
                opt.step(lambda: nn.functional.cross_entropy(model(x), y))
        self.assertGreater(accuracy(model, data.digits(200, shift=0, seed=2)), 0.9)


class LearningTest(unittest.TestCase):
    def setUp(self) -> None:
        wg.manual_seed(0)

    def test_mlp_reads_digits(self) -> None:
        model = nn.Sequential(nn.Linear(35, 32), nn.ReLU(), nn.Linear(32, 10))
        fit(model, optim.Adam(model.parameters(), lr=1e-2), data.digits(1000, seed=1), epochs=15)
        self.assertGreater(accuracy(model, data.digits(300, seed=2)), 0.85)

    def test_convnet_reads_digits(self) -> None:
        model = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.DepthwiseConv2d(8, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2), nn.Flatten(), nn.Linear(3 * 2 * 8, 10),
        )
        fit(model, optim.AdamW(model.parameters(), lr=2e-2), data.digits(600, seed=1, images=True), epochs=10)
        self.assertGreater(accuracy(model, data.digits(300, seed=2, images=True)), 0.75)

    def test_sgd_separates_spirals(self) -> None:
        model = nn.Sequential(nn.Linear(2, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 3))
        train = data.spirals(300, seed=1)
        fit(model, optim.SGD(model.parameters(), lr=0.1, momentum=0.9), train, epochs=80)
        self.assertGreater(accuracy(model, data.spirals(300, seed=2)), 0.9)

    def test_recurrent_layers_predict_sines(self) -> None:
        train = data.sines(128, length=16, seed=1)
        for cls in (nn.RNN, nn.GRU):
            with self.subTest(cls.__name__):
                body, head = cls(1, 12), nn.Linear(12, 1)
                params = [*body.parameters(), *head.parameters()]
                opt = optim.Adam(params, lr=2e-2)
                for _ in range(12):
                    for x, y in data.DataLoader(train, batch_size=32, shuffle=True, seed=0):
                        loss = nn.functional.mse_loss(head(body(x)[0]), y)
                        opt.zero_grad()
                        loss.backward()
                        optim.clip_grad_norm(params, 1.0)
                        opt.step()
                self.assertLess(loss.item(), 0.03)

    def test_attention_finds_the_marked_token(self) -> None:
        """The first token names a digit; every place has to repeat it."""
        ids = np.random.default_rng(0).integers(0, 6, (256, 5))
        task = data.TensorDataset(ids, np.repeat(ids[:, :1], 5, axis=1))

        class Model(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embed = nn.Embedding(6, 16)
                self.place = nn.Parameter(wg.randn(5, 16).data * 0.5)
                self.attention = nn.SelfAttention(16, heads=2, causal=True)
                self.out = nn.Linear(16, 6)

            def forward(self, x: Tensor) -> Tensor:
                return self.out(self.attention(self.embed(x) + self.place))

        model = Model()
        fit(model, optim.Adam(model.parameters(), lr=2e-2), task, epochs=15)
        self.assertGreater(accuracy(model, task), 0.95)

    def test_model_learns_a_text(self) -> None:
        text = "the bee dances. the bee waggles. " * 4
        windows = data.text_windows(text, context=8)

        class Model(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embed = nn.Embedding(len(windows.vocab), 12)
                self.body = nn.Sequential(nn.Flatten(), nn.Linear(96, 48), nn.GELU(), nn.Dropout(0.05),
                                          nn.Linear(48, len(windows.vocab)))

            def forward(self, x: Tensor) -> Tensor:
                return self.body(self.embed(x))

        model = Model()
        fit(model, optim.Adam(model.parameters(), lr=1e-2), windows, epochs=15)
        self.assertGreater(accuracy(model, windows), 0.9)


if __name__ == "__main__":
    unittest.main()
