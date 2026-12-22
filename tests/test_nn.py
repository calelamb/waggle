import os
import tempfile
import unittest

import numpy as np
from gradcheck import check, leaf64

import waggle as wg
from waggle import functional as F
from waggle import nn
from waggle.tensor import Tensor


def checked(layer: nn.Module, *inputs: Tensor, pick: int | None = None) -> None:
    """Gradient check of a layer in float64, for its inputs and all its parameters."""
    layer.astype(np.float64)

    def run() -> Tensor:
        out = layer(*inputs)
        return out if pick is None else out[pick]

    leaves = [x for x in inputs if x.requires_grad] + list(layer.parameters())
    check(run, leaves)


class ModuleTest(unittest.TestCase):
    def make(self) -> nn.Sequential:
        return nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2))

    def test_names_and_walking(self) -> None:
        model = self.make()
        self.assertEqual([n for n, _ in model.named_parameters()], ["0.weight", "0.bias", "2.weight", "2.bias"])
        self.assertEqual(len(list(model.children())), 3)
        self.assertEqual(len(list(model.modules())), 4)
        self.assertEqual(len(model), 3)
        self.assertIsInstance(model[1], nn.ReLU)

    def test_shared_parameters_are_listed_once(self) -> None:
        layer = nn.Linear(2, 2)
        self.assertEqual(len(list(nn.Sequential(layer, layer).parameters())), 2)

    def test_train_eval(self) -> None:
        model = self.make()
        model.eval()
        self.assertFalse(any(m.training for m in model.modules()))
        model.train()
        self.assertTrue(all(m.training for m in model.modules()))

    def test_state_dict_round_trip(self) -> None:
        wg.manual_seed(0)
        model, other = self.make(), self.make()
        x = wg.randn(5, 3)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "model.npz")
            wg.save(model, path)
            other.load_state_dict(wg.load(path))
        np.testing.assert_array_equal(model(x).data, other(x).data)
        state = model.state_dict()
        state["0.weight"][:] = 0
        self.assertTrue(np.any(model[0].weight.data))

    def test_load_state_dict_complains(self) -> None:
        model = self.make()
        state = model.state_dict()
        with self.assertRaisesRegex(KeyError, "0.bias"):
            model.load_state_dict({k: v for k, v in state.items() if k != "0.bias"})
        with self.assertRaisesRegex(KeyError, "extra"):
            model.load_state_dict({**state, "extra": np.zeros(1)})
        with self.assertRaisesRegex(ValueError, "shape"):
            model.load_state_dict({**state, "0.bias": np.zeros(9)})

    def test_hooks_are_used(self) -> None:
        layer = nn.Linear(2, 2)
        x = Tensor([[1.0, 1.0]])
        seen: list[str] = []
        layer.weight_for_use = lambda: layer.weight * 0.0
        layer.observe = lambda name, t: (seen.append(name), t)[1]
        np.testing.assert_array_equal(layer(x).data, layer.bias.data[None])
        self.assertEqual(seen, ["output"])

    def test_everything_stays_float32(self) -> None:
        x = wg.Tensor(wg.randn(2, 3, 4).data, requires_grad=True)
        for layer in (nn.Linear(4, 4), nn.GELU(), nn.Dropout(0.5), nn.SelfAttention(4, 2, causal=True),
                      nn.GRU(4, 4), nn.RNN(4, 4)):
            out = layer(x)
            out = out[0] if isinstance(out, tuple) else out
            out.sum().backward()
            types = {out.dtype, *(p.grad.dtype for p in layer.parameters())}
            self.assertEqual(types, {np.dtype(np.float32)}, type(layer).__name__)

    def test_bad_input_is_explained(self) -> None:
        with self.assertRaisesRegex(ValueError, "Linear"):
            nn.Linear(3, 2)(wg.zeros(4, 5))
        with self.assertRaisesRegex(ValueError, "Conv2d"):
            nn.Conv2d(3, 2, 3)(wg.zeros(1, 5, 5, 1))
        with self.assertRaisesRegex(ValueError, "ids"):
            nn.Embedding(4, 2)(Tensor([[4.0]]))
        with self.assertRaisesRegex(ValueError, "ids"):
            nn.Embedding(4, 2)(Tensor([[0.5]]))
        with self.assertRaisesRegex(ValueError, "heads"):
            nn.SelfAttention(5, heads=2)
        with self.assertRaisesRegex(NotImplementedError, "forward"):
            nn.Module()(1)


class LayerGradientTest(unittest.TestCase):
    def setUp(self) -> None:
        wg.manual_seed(1)

    def test_linear(self) -> None:
        checked(nn.Linear(4, 3), leaf64((2, 4), 1))
        checked(nn.Linear(4, 3, bias=False), leaf64((2, 5, 4), 2))

    def test_embeddings(self) -> None:
        ids = Tensor([[0, 2, 2], [1, 4, 0]])
        checked(nn.Embedding(5, 3), ids)
        checked(nn.EmbeddingSum(5, 3), ids)
        layer = nn.EmbeddingSum(5, 3)
        np.testing.assert_allclose(layer(ids).data[0], layer.weight.data[[0, 2, 2]].sum(0), rtol=1e-6)

    def test_conv2d(self) -> None:
        for kernel, stride, padding in [(3, 1, 0), (3, 2, 1), ((2, 3), 1, 1), (1, 1, 0)]:
            with self.subTest(kernel=kernel, stride=stride, padding=padding):
                checked(nn.Conv2d(2, 3, kernel, stride, padding), leaf64((2, 5, 6, 2), 3))
                checked(nn.DepthwiseConv2d(2, kernel, stride, padding), leaf64((2, 5, 6, 2), 4))

    def test_conv2d_values(self) -> None:
        x = np.random.default_rng(0).standard_normal((1, 4, 5, 2)).astype(np.float32)
        layer, depth = nn.Conv2d(2, 3, 3, padding=1), nn.DepthwiseConv2d(2, 3, stride=2)
        padded = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
        out = layer(Tensor(x)).data
        self.assertEqual(out.shape, (1, 4, 5, 3))
        expected = layer.bias.data[1] + np.sum(layer.weight.data[1] * padded[0, 2:5, 3:6])
        self.assertAlmostEqual(float(out[0, 2, 3, 1]), float(expected), places=5)
        out = depth(Tensor(x)).data
        self.assertEqual(out.shape, (1, 1, 2, 2))
        expected = depth.bias.data[1] + np.sum(depth.weight.data[1] * x[0, 0:3, 2:5, 1])
        self.assertAlmostEqual(float(out[0, 0, 1, 1]), float(expected), places=5)

    def test_pooling_and_flatten(self) -> None:
        for size, stride in [(2, None), (3, 1), (2, 3)]:
            with self.subTest(size=size, stride=stride):
                checked(nn.MaxPool2d(size, stride), leaf64((2, 5, 5, 3), 5))
                checked(nn.AvgPool2d(size, stride), leaf64((2, 5, 5, 3), 6))
        x = Tensor(np.arange(16.0).reshape(1, 4, 4, 1))
        np.testing.assert_array_equal(nn.MaxPool2d(2)(x).data.ravel(), [5, 7, 13, 15])
        np.testing.assert_array_equal(nn.AvgPool2d(2)(x).data.ravel(), [2.5, 4.5, 10.5, 12.5])
        checked(nn.Flatten(), leaf64((2, 3, 4), 7))
        self.assertEqual(nn.Flatten()(x).shape, (1, 16))

    def test_activations(self) -> None:
        for layer in (nn.ReLU(), nn.Tanh(), nn.Sigmoid(), nn.GELU(), nn.HardTanh(), nn.HardTanh(-0.3, 0.6)):
            with self.subTest(type(layer).__name__):
                checked(layer, leaf64((3, 7), 8, -2.0, 2.0))

    def test_dropout(self) -> None:
        layer = nn.Dropout(0.25)
        out = layer(wg.ones(20000)).data
        self.assertEqual({round(float(v), 4) for v in np.unique(out)}, {0.0, 1.3333})
        self.assertAlmostEqual(float(out.mean()), 1.0, delta=0.03)
        layer.eval()
        np.testing.assert_array_equal(layer(wg.ones(5)).data, np.ones(5))
        x = leaf64((3, 4), 1)

        def run() -> Tensor:
            wg.manual_seed(5)
            return F.dropout(x, 0.5, training=True)

        check(run, [x])
        with self.assertRaises(ValueError):
            nn.Dropout(1.0)

    def test_recurrent(self) -> None:
        for cls in (nn.RNN, nn.GRU):
            with self.subTest(cls.__name__):
                checked(cls(3, 4), leaf64((2, 5, 3), 9), pick=0)
                checked(cls(3, 4), leaf64((2, 3, 3), 10), leaf64((2, 4), 11), pick=1)

    def test_recurrent_step_matches_forward(self) -> None:
        for cls in (nn.RNN, nn.GRU):
            layer = cls(3, 4)
            x = wg.randn(2, 5, 3)
            outputs, last = layer(x)
            self.assertEqual((outputs.shape, last.shape), ((2, 5, 4), (2, 4)))
            state = None
            for t in range(5):
                state = layer.step(x[:, t], state)
            np.testing.assert_allclose(state.data, last.data, rtol=1e-6)
            np.testing.assert_array_equal(outputs.data[:, -1], last.data)

    def test_attention(self) -> None:
        for heads, causal in [(1, False), (1, True), (2, True)]:
            with self.subTest(heads=heads, causal=causal):
                checked(nn.SelfAttention(4, heads, causal), leaf64((2, 3, 4), 12))

    def test_causal_mask_hides_the_future(self) -> None:
        layer = nn.SelfAttention(4, heads=2, causal=True)
        x = wg.randn(1, 5, 4)
        changed = x.numpy()
        changed[0, 3:] += 1.0
        a, b = layer(x).data, layer(Tensor(changed)).data
        np.testing.assert_allclose(a[0, :3], b[0, :3], rtol=1e-6)
        self.assertGreater(float(np.abs(a[0, 3:] - b[0, 3:]).max()), 1e-4)


class LossTest(unittest.TestCase):
    def test_cross_entropy(self) -> None:
        logits = leaf64((4, 3), 1, -2.0, 2.0)
        target = np.array([0, 2, 1, 2])
        for reduction in ("mean", "sum", "none"):
            check(lambda: nn.functional.cross_entropy(logits, target, reduction), [logits])
        picked = logits.data[np.arange(4), target]
        expected = np.mean(np.log(np.exp(logits.data).sum(1)) - picked)
        self.assertAlmostEqual(nn.functional.cross_entropy(logits, target).item(), expected, places=12)
        steps = leaf64((2, 5, 3), 2)
        check(lambda: nn.functional.cross_entropy(steps, np.ones((2, 5))), [steps])
        with self.assertRaisesRegex(ValueError, "class"):
            nn.functional.cross_entropy(logits, np.array([0, 1, 2, 3]))
        with self.assertRaisesRegex(ValueError, "shape"):
            nn.functional.cross_entropy(logits, np.array([0, 1]))

    def test_mse_and_bce(self) -> None:
        a, b = leaf64((3, 4), 3, -4.0, 4.0), leaf64((3, 4), 4, 0.05, 0.95)
        check(lambda: nn.functional.mse_loss(a, b), [a, b])
        check(lambda: nn.functional.bce_with_logits(a, b.data), [a])
        value = nn.functional.bce_with_logits(a, b.data, "none").data
        prob = 1 / (1 + np.exp(-a.data))
        np.testing.assert_allclose(value, -(b.data * np.log(prob) + (1 - b.data) * np.log(1 - prob)))
        extreme = nn.functional.bce_with_logits(Tensor([1000.0, -1000.0]), [1.0, 0.0])
        self.assertEqual(extreme.item(), 0.0)
        with self.assertRaisesRegex(ValueError, "shape"):
            nn.functional.mse_loss(a, a.data[0])
        with self.assertRaisesRegex(ValueError, "reduction"):
            nn.functional.mse_loss(a, a, "max")


if __name__ == "__main__":
    unittest.main()
