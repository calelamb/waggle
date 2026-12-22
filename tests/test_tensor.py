import unittest

import numpy as np
from gradcheck import check, leaf64

import waggle as wg
from waggle import functional as F
from waggle.tensor import Tensor


class BasicsTest(unittest.TestCase):
    def test_float32_by_default(self) -> None:
        self.assertEqual(Tensor([1, 2, 3]).data.dtype, np.float32)
        self.assertEqual((Tensor([1.0]) * 2 + 1).data.dtype, np.float32)

    def test_numpy_on_the_left(self) -> None:
        out = np.ones(3, dtype=np.float32) * Tensor([1.0, 2.0, 3.0], requires_grad=True)
        self.assertIsInstance(out, Tensor)
        self.assertTrue(out.requires_grad)

    def test_item_and_numpy(self) -> None:
        self.assertEqual(Tensor([[2.5]]).item(), 2.5)
        with self.assertRaisesRegex(ValueError, "one value"):
            Tensor([1.0, 2.0]).item()
        t = Tensor([1.0, 2.0])
        t.numpy()[0] = 9.0
        self.assertEqual(t.data[0], 1.0)

    def test_backward_needs_scalar_or_gradient(self) -> None:
        x = Tensor([1.0, 2.0], requires_grad=True)
        with self.assertRaisesRegex(RuntimeError, "scalar"):
            (x * 2).backward()
        with self.assertRaisesRegex(ValueError, "shape"):
            (x * 2).backward(np.ones(3))
        with self.assertRaisesRegex(RuntimeError, "requires_grad"):
            Tensor([1.0]).backward()

    def test_gradients_accumulate_and_shared_nodes(self) -> None:
        x = Tensor([3.0], requires_grad=True)
        y = x * x
        (y + y).backward()
        self.assertEqual(x.grad[0], 12.0)
        (x * 1).backward()
        self.assertEqual(x.grad[0], 13.0)

    def test_deep_chain_has_no_recursion_limit(self) -> None:
        x = Tensor([1.0], requires_grad=True)
        y = x
        for _ in range(5000):
            y = y + 1.0
        y.backward()
        self.assertEqual(x.grad[0], 1.0)

    def test_no_grad_and_detach(self) -> None:
        x = Tensor([1.0], requires_grad=True)
        with wg.no_grad():
            self.assertFalse((x * 2).requires_grad)
        self.assertTrue((x * 2).requires_grad)
        self.assertFalse(x.detach().requires_grad)

        @wg.no_grad()
        def double() -> Tensor:
            return x * 2

        self.assertFalse(double().requires_grad)

    def test_manual_seed_repeats(self) -> None:
        wg.manual_seed(3)
        a = wg.randn(4).numpy()
        wg.manual_seed(3)
        np.testing.assert_array_equal(a, wg.randn(4).numpy())

    def test_shape_errors_are_clear(self) -> None:
        with self.assertRaisesRegex(ValueError, "matmul"):
            Tensor(np.ones((2, 3))) @ Tensor(np.ones((2, 3)))
        with self.assertRaises(ValueError):
            Tensor(np.ones((2, 3))) + Tensor(np.ones((2, 4)))

    def test_import_is_lazy(self) -> None:
        with self.assertRaises(AttributeError):
            wg.not_a_thing


class GradientTest(unittest.TestCase):
    def test_binary_operators_with_broadcasting(self) -> None:
        a = leaf64((2, 3), 1, 0.5, 2.0)
        for shape in [(2, 3), (3,), (1, 3), (2, 1), (1,), (4, 2, 3), ()]:
            b = leaf64(shape, 2, 0.5, 2.0)
            for op in (lambda: a + b, lambda: a - b, lambda: a * b, lambda: a / b, lambda: b - a, lambda: a**b):
                with self.subTest(shape=shape):
                    check(op, [a, b])

    def test_operators_with_numbers(self) -> None:
        a = leaf64((3,), 1, 0.5, 2.0)
        check(lambda: 2.0 - a + 1.0 / a + a**3 - (-a) * 2 + 2.0**a, [a])

    def test_elementwise(self) -> None:
        a = leaf64((3, 4), 4, 0.2, 2.0)
        b = leaf64((3, 4), 5, -2.0, 2.0)
        for name in ("exp", "log", "sqrt", "tanh", "sigmoid", "relu"):
            with self.subTest(name):
                check(lambda: getattr(a, name)(), [a])
        check(lambda: b.abs() + b.relu() + b.tanh() + b.sigmoid(), [b])
        check(lambda: b.clip(-0.5, 0.5) + F.gelu(b), [b])

    def test_reductions(self) -> None:
        a = leaf64((2, 3, 4), 6)
        for dim in (None, 0, -1, (0, 2)):
            for keep in (False, True):
                with self.subTest(dim=dim, keep=keep):
                    check(lambda: a.sum(dim, keep), [a])
                    check(lambda: a.mean(dim, keep), [a])
        for dim in (None, 0, 1, -1):
            check(lambda: a.max(dim), [a])
        self.assertEqual(a.max(1, keepdim=True).shape, (2, 1, 4))
        np.testing.assert_array_equal(a.argmax(-1), a.data.argmax(-1))

    def test_shapes(self) -> None:
        a = leaf64((2, 3, 4), 8)
        check(lambda: a.reshape(4, 6), [a])
        check(lambda: a.reshape((-1,)), [a])
        self.assertEqual(a.reshape(np.int64(24)).shape, (24,))
        check(lambda: a.transpose(), [a])
        check(lambda: a.transpose(0, 2), [a])
        check(lambda: a.permute(2, 0, 1), [a])
        self.assertEqual(a.permute(2, 0, 1).shape, (4, 2, 3))
        self.assertEqual(a.T.shape, (2, 4, 3))

    def test_indexing(self) -> None:
        a = leaf64((4, 5), 9)
        rows = np.array([0, 2, 2, 3])
        for key in (1, (slice(None), 2), slice(1, 3), rows, (rows, np.array([1, 4, 4, 0])), (..., -1)):
            with self.subTest(key=key):
                check(lambda: a[key], [a])
        np.testing.assert_array_equal(a[Tensor([1, 0])].data, a.data[[1, 0]])

    def test_concat_and_stack(self) -> None:
        a, b = leaf64((2, 3), 1), leaf64((2, 2), 2)
        check(lambda: F.concat([a, b], dim=1), [a, b])
        check(lambda: F.concat([a, a], dim=0), [a])
        c = leaf64((2, 3), 3)
        for dim in (0, 1, -1):
            check(lambda: F.stack([a, c], dim=dim), [a, c])

    def test_matmul(self) -> None:
        shapes = [((3, 4), (4, 2)), ((4,), (4,)), ((4,), (4, 2)), ((3, 4), (4,)),
                  ((2, 3, 4), (2, 4, 5)), ((2, 3, 4), (4, 5)), ((4,), (2, 4, 3)), ((2, 1, 3, 4), (5, 4, 2))]
        for left, right in shapes:
            with self.subTest(left=left, right=right):
                a, b = leaf64(left, 1), leaf64(right, 2)
                self.assertEqual((a @ b).shape, np.matmul(a.data, b.data).shape)
                check(lambda: a @ b, [a, b])

    def test_softmax(self) -> None:
        a = leaf64((3, 4), 10, -3.0, 3.0)
        for dim in (0, -1):
            check(lambda: a.softmax(dim), [a])
            check(lambda: a.log_softmax(dim), [a])
        big = Tensor([[1000.0, 0.0]]).softmax()
        np.testing.assert_allclose(big.data, [[1.0, 0.0]])
        self.assertTrue(np.isfinite(Tensor([1000.0, -1000.0]).log_softmax().data).all())


if __name__ == "__main__":
    unittest.main()
