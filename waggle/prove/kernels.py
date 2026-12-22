"""The interpreter's operations for many runs at once.

Every array has the runs in front: [B, *shape], where B is the number of runs or 1 for what is the same
in all of them (weights). COPY is not here: it moves bytes and never looks at the numbers.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from waggle.export.graph import CAUSAL, Op, Operation
from waggle.interp import requant, round_shift


def together(x: list[np.ndarray]) -> list[np.ndarray]:
    """All arrays with the same number of runs."""
    runs = max(len(a) for a in x)
    return [np.broadcast_to(a, (runs, *a.shape[1:])) for a in x]


def _linear(op: Operation, x: list[np.ndarray]) -> np.ndarray:
    a, w = x[0], x[1][0]
    bias = x[2][0] if len(x) > 2 else 0
    return requant(np.matmul(a, w.T) + bias, op)


def check_ids(largest: int, rows: int) -> None:
    if largest >= rows:
        raise ValueError(f"id {largest} is outside of a table with {rows} rows")


def _embed(op: Operation, x: list[np.ndarray]) -> np.ndarray:
    ids, table = x
    check_ids(int(ids.max()), table.shape[1])
    ids, table = together([ids, table])
    rows = table[np.arange(len(ids))[:, None], ids]
    return rows if op.code == Op.EMBED else requant(rows.sum(axis=1), op)


def _lut(op: Operation, x: list[np.ndarray]) -> np.ndarray:
    a, table = together(x)
    picked = np.take_along_axis(table, a.reshape(len(a), -1) + 128, axis=1)
    return picked.reshape(a.shape)


def _add(op: Operation, x: list[np.ndarray]) -> np.ndarray:
    return round_shift(x[0] * op.mult + x[1] * op.params[0], op)


def _mul(op: Operation, x: list[np.ndarray]) -> np.ndarray:
    return requant(x[0] * x[1], op)


def _concat(op: Operation, x: list[np.ndarray]) -> np.ndarray:
    return np.concatenate(together(x), axis=-1)


def conv_sums(a: np.ndarray, w: np.ndarray, op: Operation) -> np.ndarray:
    """The sums of a CONV2D or DWCONV2D before the bias: a [B, h, w, c], w as in the file."""
    stride, pad = op.params[0], op.params[1]
    depthwise = op.code == Op.DWCONV2D
    kh, kw = w.shape[1], w.shape[2]
    padded = np.pad(a, ((0, 0), (pad, pad), (pad, pad), (0, 0)))
    rows = (padded.shape[1] - kh) // stride + 1
    columns = (padded.shape[2] - kw) // stride + 1
    sums = np.zeros((len(a), rows, columns, len(w)), dtype=np.int64)
    flat = w.reshape(len(w), -1).T
    for i in range(rows):
        for j in range(columns):
            window = padded[:, i * stride:i * stride + kh, j * stride:j * stride + kw]
            if depthwise:
                sums[:, i, j] = np.einsum("ckl,nklc->nc", w, window)
            else:
                sums[:, i, j] = window.reshape(len(a), -1) @ flat
    return sums


def _conv(op: Operation, x: list[np.ndarray]) -> np.ndarray:
    bias = x[2][0] if len(x) > 2 else 0
    return requant(conv_sums(x[0], x[1][0], op) + bias, op)


def pool_values(a: np.ndarray, op: Operation) -> np.ndarray:
    """The largest number or the sum of every window: a [B, h, w, c]."""
    size, stride = op.params[0], op.params[1]
    rows = (a.shape[1] - size) // stride + 1
    columns = (a.shape[2] - size) // stride + 1
    out = np.zeros((len(a), rows, columns, a.shape[3]), dtype=np.int64)
    for i in range(rows):
        for j in range(columns):
            window = a[:, i * stride:i * stride + size, j * stride:j * stride + size]
            out[:, i, j] = window.max(axis=(1, 2)) if op.code == Op.MAXPOOL2D else window.sum(axis=(1, 2))
    return out


def _pool(op: Operation, x: list[np.ndarray]) -> np.ndarray:
    out = pool_values(x[0], op)
    return out if op.code == Op.MAXPOOL2D else requant(out, op)


def _matmul(op: Operation, x: list[np.ndarray]) -> np.ndarray:
    return requant(np.matmul(x[0], np.swapaxes(x[1], -1, -2)), op)


def _wsum(op: Operation, x: list[np.ndarray]) -> np.ndarray:
    return requant(np.matmul(x[0], x[1]), op)


def _softmax(op: Operation, x: list[np.ndarray]) -> np.ndarray:
    a, table = together(x)
    rows = a if a.ndim == 3 else a[:, None, :]
    height, width = rows.shape[1:]
    counted = np.ones((height, width), dtype=bool)
    if op.flags & CAUSAL:
        counted = np.arange(width)[None, :] <= np.arange(height)[:, None]
    top = np.where(counted, rows, np.iinfo(np.int32).min).max(axis=2, keepdims=True)
    places = np.clip(top - rows, 0, 255)    # places that don't count are masked below
    u = np.take_along_axis(table, places.reshape(len(rows), -1), axis=1).reshape(rows.shape) * counted
    total = u.sum(axis=2, keepdims=True)
    out = np.where(total > 0, (u * 127 + total // 2) // np.maximum(total, 1), 0) * counted
    return out.reshape(a.shape)


def _argmax(op: Operation, x: list[np.ndarray]) -> np.ndarray:
    a = x[0]
    rows = a if a.ndim == 3 else a[:, None, :]
    return rows.argmax(axis=2)


def _requant(op: Operation, x: list[np.ndarray]) -> np.ndarray:
    return requant(x[0], op)


KERNELS: dict[Op, Callable[[Operation, list[np.ndarray]], np.ndarray]] = {
    Op.LINEAR: _linear, Op.EMBED: _embed, Op.EMBED_SUM: _embed, Op.LUT: _lut, Op.ADD: _add, Op.MUL: _mul,
    Op.CONCAT: _concat, Op.CONV2D: _conv, Op.DWCONV2D: _conv, Op.MAXPOOL2D: _pool, Op.AVGPOOL2D: _pool,
    Op.MATMUL: _matmul, Op.SOFTMAX: _softmax, Op.WSUM: _wsum, Op.ARGMAX: _argmax, Op.REQUANT: _requant,
}
