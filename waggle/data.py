"""Datasets, the DataLoader and small sets that are generated here, without downloads.

>>> loader = data.DataLoader(data.digits(500), batch_size=32, shuffle=True, seed=0)
>>> for x, y in loader:
...     ...
"""
from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np

from waggle.tensor import Tensor, generator


class Dataset:
    """Subclass it with __len__ and __getitem__(i) returning a tuple of arrays or numbers."""

    def __len__(self) -> int:
        raise NotImplementedError

    def __getitem__(self, i: int) -> tuple[Any, ...]:
        raise NotImplementedError


class TensorDataset(Dataset):
    """Arrays with the same first length. Example: ``TensorDataset(x, y)``"""

    def __init__(self, *arrays: Any) -> None:
        self.arrays = tuple(np.asarray(getattr(a, "data", a) if isinstance(a, Tensor) else a) for a in arrays)
        if not self.arrays or len({len(a) for a in self.arrays}) != 1:
            raise ValueError("TensorDataset needs arrays of the same length")

    def __len__(self) -> int:
        return len(self.arrays[0])

    def __getitem__(self, i: Any) -> tuple[Any, ...]:
        return tuple(a[i] for a in self.arrays)


class DataLoader:
    """Batches of Tensors. With shuffle=True each pass has a new order that follows from the seed."""

    def __init__(
        self, dataset: Dataset, batch_size: int = 1, shuffle: bool = False, drop_last: bool = False,
        seed: int | None = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, not {batch_size}")
        self.dataset, self.batch_size = dataset, batch_size
        self.shuffle, self.drop_last = shuffle, drop_last
        seed = int(generator().integers(2**63)) if seed is None else seed
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        full, rest = divmod(len(self.dataset), self.batch_size)
        return full + (1 if rest and not self.drop_last else 0)

    def __iter__(self) -> Iterator[tuple[Tensor, ...]]:
        count = len(self.dataset)
        order = self._rng.permutation(count) if self.shuffle else np.arange(count)
        for number in range(len(self)):
            yield self._batch(order[number * self.batch_size : (number + 1) * self.batch_size])

    def _batch(self, picked: np.ndarray) -> tuple[Tensor, ...]:
        if isinstance(self.dataset, TensorDataset):
            return tuple(Tensor(column) for column in self.dataset[picked])
        rows = [self.dataset[int(i)] for i in picked]
        return tuple(Tensor(np.stack([np.asarray(v) for v in column])) for column in zip(*rows, strict=True))


_GLYPHS = (
    "01110 10001 10011 10101 11001 10001 01110",
    "00100 01100 00100 00100 00100 00100 01110",
    "01110 10001 00001 00010 00100 01000 11111",
    "11110 00001 00001 01110 00001 00001 11110",
    "00010 00110 01010 10010 11111 00010 00010",
    "11111 10000 11110 00001 00001 10001 01110",
    "00110 01000 10000 11110 10001 10001 01110",
    "11111 00001 00010 00100 01000 01000 01000",
    "01110 10001 10001 01110 10001 10001 01110",
    "01110 10001 10001 01111 00001 00010 01100",
)


def _glyphs() -> np.ndarray:
    """The ten digits as [10, 7, 5] of 0 and 1."""
    return np.array(
        [[[int(dot) for dot in row] for row in glyph.split()] for glyph in _GLYPHS], dtype=np.float32,
    )


def digits(
    count: int = 1000, noise: float = 0.03, shift: int = 1, seed: int = 0, images: bool = False,
) -> TensorDataset:
    """Bitmap digits 7 high and 5 wide, moved by up to `shift` pixels, each pixel flipped with chance `noise`.

    x is [count, 35], or [count, 7, 5, 1] with images=True; y is the digit.

    Example: ``x, y = data.digits(100).arrays``
    """
    if count < 1 or shift < 0 or not 0 <= noise <= 1:
        raise ValueError("digits needs count >= 1, shift >= 0 and noise between 0 and 1")
    rng = np.random.default_rng(seed)
    labels = rng.permutation(np.arange(count) % 10)
    wide = np.pad(_glyphs(), ((0, 0), (shift, shift), (shift, shift)))
    tops, lefts = rng.integers(0, 2 * shift + 1, (2, count))
    rows = tops[:, None, None] + np.arange(7)[None, :, None]
    cols = lefts[:, None, None] + np.arange(5)[None, None, :]
    pictures = wide[labels[:, None, None], rows, cols]
    pictures = np.abs(pictures - (rng.random(pictures.shape) < noise)).astype(np.float32)
    return TensorDataset(pictures.reshape((count, 7, 5, 1) if images else (count, 35)), labels)


def spirals(count: int = 300, classes: int = 3, noise: float = 0.02, seed: int = 0) -> TensorDataset:
    """Points on `classes` arms that wind around each other, inside [-1, 1]. x [count, 2], y the arm."""
    if count < 1 or classes < 2 or noise < 0:
        raise ValueError("spirals needs count >= 1, classes >= 2 and noise >= 0")
    rng = np.random.default_rng(seed)
    labels = np.arange(count) % classes
    radius = rng.uniform(0.05, 0.95, count)
    angle = 2 * np.pi * labels / classes + 4.0 * radius
    points = radius[:, None] * np.stack([np.cos(angle), np.sin(angle)], axis=1)
    points = np.clip(points + rng.normal(0, noise, points.shape), -1, 1)
    return TensorDataset(points.astype(np.float32), labels)


def sines(count: int = 200, length: int = 20, noise: float = 0.0, seed: int = 0) -> TensorDataset:
    """Waves with random speed and start. x [count, length, 1]; y is x one moment later."""
    if count < 1 or length < 1 or noise < 0:
        raise ValueError("sines needs count >= 1, length >= 1 and noise >= 0")
    rng = np.random.default_rng(seed)
    speed = rng.uniform(0.2, 0.6, (count, 1))
    start = rng.uniform(0, 2 * np.pi, (count, 1))
    wave = np.sin(start + speed * np.arange(length + 1))
    wave = (wave + rng.normal(0, noise, wave.shape)).astype(np.float32)[..., None]
    return TensorDataset(wave[:, :-1], wave[:, 1:])


class TextWindows(TensorDataset):
    """Windows over a text, made by text_windows. `vocab` lists the characters; an id is a position in it."""

    def __init__(self, text: str, context: int) -> None:
        if context < 1 or len(text) <= context:
            raise ValueError(f"context must be at least 1 and shorter than the text ({len(text)} characters)")
        self.vocab = sorted(set(text))
        if len(self.vocab) > 256:
            raise ValueError(f"the text has {len(self.vocab)} different characters, at most 256 fit into a byte")
        self._ids = {char: number for number, char in enumerate(self.vocab)}
        ids = self.encode(text)
        windows = np.lib.stride_tricks.sliding_window_view(ids, context + 1)
        super().__init__(windows[:, :-1].copy(), windows[:, -1].copy())

    def encode(self, text: str) -> np.ndarray:
        unknown = sorted(set(text) - set(self._ids))
        if unknown:
            raise ValueError(f"characters not in the vocabulary: {unknown}")
        return np.array([self._ids[char] for char in text], dtype=np.int64)

    def decode(self, ids: Any) -> str:
        return "".join(self.vocab[int(i)] for i in np.asarray(getattr(ids, "data", ids)).ravel())


def text_windows(text: str, context: int) -> TextWindows:
    """x: `context` character ids, y: the id that comes next.

    Example: ``windows = text_windows("to be or not to be", context=4)``
    """
    return TextWindows(text, context)
