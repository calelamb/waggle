"""The differentiable building blocks. Each returns a Tensor that knows its own backward step."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from waggle.tensor import Tensor


def as_tensor(value: Any, like: Tensor | None = None) -> Tensor:
    """value as a Tensor. Plain numbers and arrays take the dtype of `like`."""
    if isinstance(value, Tensor):
        return value
    return Tensor(value, dtype=np.float32 if like is None else like.data.dtype)


def _pair(a: Any, b: Any) -> tuple[Tensor, Tensor]:
    left = as_tensor(a, b if isinstance(b, Tensor) else None)
    return left, as_tensor(b, left)


def unbroadcast(grad: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Sum a gradient back down to the shape an input had before broadcasting."""
    extra = grad.ndim - len(shape)
    grad = grad.sum(axis=tuple(range(extra))) if extra else grad
    stretched = tuple(i for i, n in enumerate(shape) if n == 1 and grad.shape[i] != 1)
    return grad.sum(axis=stretched, keepdims=True) if stretched else grad


def add(a: Any, b: Any) -> Tensor:
    a, b = _pair(a, b)
    return Tensor.from_op(a.data + b.data, (a, b), lambda g: (unbroadcast(g, a.shape), unbroadcast(g, b.shape)))


def sub(a: Any, b: Any) -> Tensor:
    a, b = _pair(a, b)
    return Tensor.from_op(a.data - b.data, (a, b), lambda g: (unbroadcast(g, a.shape), unbroadcast(-g, b.shape)))


def mul(a: Any, b: Any) -> Tensor:
    a, b = _pair(a, b)
    return Tensor.from_op(
        a.data * b.data, (a, b),
        lambda g: (unbroadcast(g * b.data, a.shape), unbroadcast(g * a.data, b.shape)),
    )


def div(a: Any, b: Any) -> Tensor:
    a, b = _pair(a, b)
    out = a.data / b.data
    return Tensor.from_op(
        out, (a, b),
        lambda g: (unbroadcast(g / b.data, a.shape), unbroadcast(-g * out / b.data, b.shape)),
    )


def power(a: Any, b: Any) -> Tensor:
    """a ** b. The gradient for the exponent is taken as 0 where the base is not positive."""
    a, b = _pair(a, b)
    out = a.data**b.data

    def backward(g: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
        base = unbroadcast(g * b.data * a.data ** (b.data - 1), a.shape) if a.requires_grad else None
        if not b.requires_grad:
            return base, None
        logs = np.log(np.where(a.data > 0, a.data, 1))
        return base, unbroadcast(g * out * logs, b.shape)

    return Tensor.from_op(out, (a, b), backward)


def matmul(a: Any, b: Any) -> Tensor:
    """Matrix product with NumPy's rules for 1 and more than 2 dimensions."""
    a, b = _pair(a, b)
    if a.ndim == 0 or b.ndim == 0:
        raise ValueError("matmul needs at least 1 dimension on both sides")
    left = a.data[None, :] if a.ndim == 1 else a.data
    right = b.data[:, None] if b.ndim == 1 else b.data
    if left.shape[-1] != right.shape[-2]:
        raise ValueError(f"matmul: shapes {a.shape} and {b.shape} do not fit together")
    full = left @ right
    out = full
    if b.ndim == 1:
        out = out[..., 0]
    if a.ndim == 1:
        out = out[..., 0] if b.ndim == 1 else out[..., 0, :]

    def backward(g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        g = g.reshape(full.shape)
        grad_left = unbroadcast(g @ np.swapaxes(right, -1, -2), left.shape)
        grad_right = unbroadcast(np.swapaxes(left, -1, -2) @ g, right.shape)
        return grad_left.reshape(a.shape), grad_right.reshape(b.shape)

    return Tensor.from_op(out, (a, b), backward)


def exp(x: Tensor) -> Tensor:
    out = np.exp(x.data)
    return Tensor.from_op(out, (x,), lambda g: (g * out,))


def log(x: Tensor) -> Tensor:
    return Tensor.from_op(np.log(x.data), (x,), lambda g: (g / x.data,))


def absolute(x: Tensor) -> Tensor:
    return Tensor.from_op(np.abs(x.data), (x,), lambda g: (g * np.sign(x.data),))


def tanh(x: Tensor) -> Tensor:
    out = np.tanh(x.data)
    return Tensor.from_op(out, (x,), lambda g: (g * (1 - out * out),))


def sigmoid_array(values: np.ndarray) -> np.ndarray:
    """1 / (1 + e^-v) without overflow."""
    decay = np.exp(-np.abs(values))
    return np.where(values >= 0, 1 / (1 + decay), decay / (1 + decay)).astype(values.dtype)


def sigmoid(x: Tensor) -> Tensor:
    out = sigmoid_array(x.data)
    return Tensor.from_op(out, (x,), lambda g: (g * out * (1 - out),))


def relu(x: Tensor) -> Tensor:
    return Tensor.from_op(np.maximum(x.data, 0), (x,), lambda g: (g * (x.data > 0),))


def clip(x: Tensor, low: float | None, high: float | None) -> Tensor:
    low = -np.inf if low is None else low
    high = np.inf if high is None else high
    if low > high:
        raise ValueError(f"clip: low {low} is above high {high}")
    out = np.clip(x.data, low, high).astype(x.data.dtype)
    return Tensor.from_op(out, (x,), lambda g: (g * ((x.data >= low) & (x.data <= high)),))


def _spread(grad: np.ndarray, shape: tuple[int, ...], dim: Any, keepdim: bool) -> np.ndarray:
    """Give the gradient of a reduction the shape of its input again."""
    if dim is not None and not keepdim:
        grad = np.expand_dims(grad, dim)
    return np.broadcast_to(grad, shape)


def total(x: Tensor, dim: Any = None, keepdim: bool = False) -> Tensor:
    out = x.data.sum(axis=dim, keepdims=keepdim)
    return Tensor.from_op(out, (x,), lambda g: (_spread(g, x.shape, dim, keepdim).copy(),))


def mean(x: Tensor, dim: Any = None, keepdim: bool = False) -> Tensor:
    out = x.data.mean(axis=dim, keepdims=keepdim)
    count = x.size // max(1, np.asarray(out).size)
    return Tensor.from_op(out, (x,), lambda g: (_spread(g, x.shape, dim, keepdim) / count,))


def amax(x: Tensor, dim: int | None = None, keepdim: bool = False) -> Tensor:
    if dim is None:
        winner = np.zeros(x.shape, dtype=bool)
        winner[np.unravel_index(x.data.argmax(), x.shape)] = True
    else:
        winner = np.zeros(x.shape, dtype=bool)
        np.put_along_axis(winner, np.expand_dims(x.data.argmax(axis=dim), dim), True, axis=dim)
    out = x.data.max(axis=dim, keepdims=keepdim)
    return Tensor.from_op(out, (x,), lambda g: (_spread(g, x.shape, dim, keepdim) * winner,))


def reshape(x: Tensor, shape: Sequence[int]) -> Tensor:
    return Tensor.from_op(x.data.reshape(tuple(shape)), (x,), lambda g: (g.reshape(x.shape),))


def transpose(x: Tensor, dim0: int, dim1: int) -> Tensor:
    return Tensor.from_op(x.data.swapaxes(dim0, dim1), (x,), lambda g: (g.swapaxes(dim0, dim1),))


def permute(x: Tensor, dims: Sequence[int]) -> Tensor:
    order = tuple(d % x.ndim for d in dims)
    back = tuple(np.argsort(order))
    return Tensor.from_op(x.data.transpose(order), (x,), lambda g: (g.transpose(back),))


def index(x: Tensor, key: Any) -> Tensor:
    def plain(part: Any) -> Any:
        return part.data.astype(np.int64) if isinstance(part, Tensor) else part

    key = tuple(plain(p) for p in key) if isinstance(key, tuple) else plain(key)

    def backward(g: np.ndarray) -> tuple[np.ndarray]:
        full = np.zeros_like(x.data)
        np.add.at(full, key, g)  # adds up places that were picked more than once
        return (full,)

    return Tensor.from_op(np.array(x.data[key]), (x,), backward)


def concat(tensors: Sequence[Tensor], dim: int = 0) -> Tensor:
    if not tensors:
        raise ValueError("concat needs at least one tensor")
    out = np.concatenate([t.data for t in tensors], axis=dim)
    cuts = np.cumsum([t.shape[dim] for t in tensors])[:-1]
    return Tensor.from_op(out, tensors, lambda g: tuple(np.split(g, cuts, axis=dim)))


def stack(tensors: Sequence[Tensor], dim: int = 0) -> Tensor:
    if not tensors:
        raise ValueError("stack needs at least one tensor")
    out = np.stack([t.data for t in tensors], axis=dim)
    return Tensor.from_op(out, tensors, lambda g: tuple(np.moveaxis(g, dim, 0)))


def log_softmax(x: Tensor, dim: int = -1) -> Tensor:
    shifted = x.data - x.data.max(axis=dim, keepdims=True)
    out = shifted - np.log(np.exp(shifted).sum(axis=dim, keepdims=True))

    def backward(g: np.ndarray) -> tuple[np.ndarray]:
        return (g - np.exp(out) * g.sum(axis=dim, keepdims=True),)

    return Tensor.from_op(out, (x,), backward)


def softmax(x: Tensor, dim: int = -1) -> Tensor:
    weights = np.exp(x.data - x.data.max(axis=dim, keepdims=True))
    out = weights / weights.sum(axis=dim, keepdims=True)

    def backward(g: np.ndarray) -> tuple[np.ndarray]:
        return (out * (g - (g * out).sum(axis=dim, keepdims=True)),)

    return Tensor.from_op(out, (x,), backward)
