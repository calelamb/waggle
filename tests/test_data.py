import unittest

import numpy as np

import waggle as wg
from waggle import data
from waggle.tensor import Tensor


class LoaderTest(unittest.TestCase):
    def dataset(self) -> data.TensorDataset:
        return data.TensorDataset(np.arange(10.0).reshape(10, 1), np.arange(10))

    def test_batches(self) -> None:
        loader = data.DataLoader(self.dataset(), batch_size=4)
        sizes = [len(x) for x, _ in loader]
        self.assertEqual((sizes, len(loader)), ([4, 4, 2], 3))
        loader = data.DataLoader(self.dataset(), batch_size=4, drop_last=True)
        self.assertEqual(([len(x) for x, _ in loader], len(loader)), ([4, 4], 2))
        x, y = next(iter(loader))
        self.assertIsInstance(x, Tensor)
        np.testing.assert_array_equal(y.data, [0, 1, 2, 3])

    def test_shuffle_with_own_seed(self) -> None:
        def order(loader: data.DataLoader) -> list[float]:
            return [float(v) for _, y in loader for v in y.data]

        a = data.DataLoader(self.dataset(), batch_size=3, shuffle=True, seed=5)
        b = data.DataLoader(self.dataset(), batch_size=3, shuffle=True, seed=5)
        first = order(a)
        wg.manual_seed(123)
        self.assertEqual(first, order(b))
        self.assertNotEqual(first, order(a))
        self.assertEqual(sorted(first), list(range(10)))

    def test_custom_dataset(self) -> None:
        class Squares(data.Dataset):
            def __len__(self) -> int:
                return 3

            def __getitem__(self, i: int) -> tuple[np.ndarray, int]:
                return np.array([i * i]), i

        x, y = next(iter(data.DataLoader(Squares(), batch_size=3)))
        np.testing.assert_array_equal(x.data, [[0], [1], [4]])
        np.testing.assert_array_equal(y.data, [0, 1, 2])

    def test_checks(self) -> None:
        with self.assertRaisesRegex(ValueError, "length"):
            data.TensorDataset(np.zeros(3), np.zeros(4))
        with self.assertRaisesRegex(ValueError, "batch_size"):
            data.DataLoader(self.dataset(), batch_size=0)


class GeneratedSetsTest(unittest.TestCase):
    def test_digits(self) -> None:
        clean = data.digits(100, noise=0.0, shift=0, seed=0)
        x, y = clean.arrays
        self.assertEqual((x.shape, y.shape), ((100, 35), (100,)))
        self.assertEqual(set(y.tolist()), set(range(10)))
        self.assertEqual(len({row.tobytes() for row in x}), 10)
        noisy = data.digits(100, seed=0)
        self.assertTrue(set(np.unique(noisy.arrays[0])) <= {0.0, 1.0})
        np.testing.assert_array_equal(noisy.arrays[0], data.digits(100, seed=0).arrays[0])
        self.assertEqual(data.digits(4, images=True).arrays[0].shape, (4, 7, 5, 1))

    def test_spirals(self) -> None:
        x, y = data.spirals(90, classes=3).arrays
        self.assertEqual((x.shape, sorted(set(y.tolist()))), ((90, 2), [0, 1, 2]))
        self.assertLessEqual(float(np.abs(x).max()), 1.0)

    def test_sines(self) -> None:
        x, y = data.sines(8, length=10).arrays
        self.assertEqual((x.shape, y.shape), ((8, 10, 1), (8, 10, 1)))
        np.testing.assert_array_equal(x[:, 1:], y[:, :-1])

    def test_text_windows(self) -> None:
        windows = data.text_windows("abcab", context=2)
        self.assertEqual(windows.vocab, ["a", "b", "c"])
        x, y = windows.arrays
        np.testing.assert_array_equal(x, [[0, 1], [1, 2], [2, 0]])
        np.testing.assert_array_equal(y, [2, 0, 1])
        self.assertEqual(windows.decode(windows.encode("cab")), "cab")
        with self.assertRaisesRegex(ValueError, "context"):
            data.text_windows("ab", context=2)
        with self.assertRaisesRegex(ValueError, "256"):
            data.text_windows("".join(chr(c) for c in range(300)), context=2)
        with self.assertRaisesRegex(ValueError, "not in"):
            windows.encode("z")


if __name__ == "__main__":
    unittest.main()
