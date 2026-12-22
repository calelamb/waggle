"""Functions on tensors: activations, joining, layers without weights, and losses.

>>> from waggle import functional as F
>>> F.cross_entropy(logits, classes).backward()
"""
from __future__ import annotations

from typing import Any

import numpy as np

from waggle import ops
from waggle.ops import as_tensor, concat, log_softmax, matmul, softmax, stack
from waggle.spatial import avg_pool2d, conv2d, depthwise_conv2d, max_pool2d
from waggle.tensor import Tensor, generator

__all__ = [
    "avg_pool2d", "bce_with_logits", "concat", "conv2d", "cross_entropy", "depthwise_conv2d", "dropout",
    "embedding", "embedding_sum", "gelu", "hardtanh", "linear", "log_softmax", "matmul", "max_pool2d",
    "mse_loss", "relu", "sigmoid", "softmax", "stack", "tanh",
]

relu = ops.relu
tanh = ops.tanh
sigmoid = ops.sigmoid


def hardtanh(x: Tensor, min_val: float = -1.0, max_val: float = 1.0) -> Tensor:
    return ops.clip(x, min_val, max_val)


def gelu(x: Tensor) -> Tensor:
    """x * Phi(x), with Phi written through tanh because NumPy has no erf (error below 0.001)."""
    bend = 0.044715
    slope = np.sqrt(2 / np.pi).item()
    inner = np.tanh(slope * (x.data + bend * x.data**3))
    out = 0.5 * x.data * (1 + inner)

    def backward(g: np.ndarray) -> tuple[np.ndarray]:
        d_inner = (1 - inner * inner) * slope * (1 + 3 * bend * x.data**2)
        return (g * 0.5 * (1 + inner + x.data * d_inner),)

    return Tensor.from_op(out, (x,), backward)


def linear(x: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
    """x [..., n] times weight [out, n], plus bias [out]."""
    out = matmul(x, weight.transpose(0, 1))
    return out if bias is None else out + bias


def as_ids(ids: Any, count: int) -> np.ndarray:
    """Check that ids are whole numbers in [0, count) and return them as integers."""
    values = np.asarray(getattr(ids, "data", ids))
    whole = values.astype(np.int64)
    if np.any(whole != values) or np.any((whole < 0) | (whole >= count)):
        raise ValueError(f"ids must be whole numbers from 0 to {count - 1}")
    return whole


def embedding(ids: Any, table: Tensor) -> Tensor:
    """The rows of table [v, d] picked by ids, shape ids.shape + [d]."""
    return ops.index(table, as_ids(ids, table.shape[0]))


def embedding_sum(ids: Any, table: Tensor) -> Tensor:
    """The sum of the picked rows over the last axis of ids."""
    return embedding(ids, table).sum(dim=-2)


def dropout(x: Tensor, p: float = 0.5, training: bool = True) -> Tensor:
    """Zero each value with probability p and scale the rest by 1 / (1 - p)."""
    if not 0 <= p < 1:
        raise ValueError(f"dropout probability must be in [0, 1), not {p}")
    if not training or p == 0:
        return x
    keep = (generator().random(x.shape) >= p).astype(x.dtype) / x.dtype.type(1 - p)
    return Tensor.from_op(x.data * keep, (x,), lambda g: (g * keep,))


def _reduce(values: Tensor, reduction: str) -> Tensor:
    if reduction == "mean":
        return values.mean()
    if reduction == "sum":
        return values.sum()
    if reduction == "none":
        return values
    raise ValueError(f"reduction must be 'mean', 'sum' or 'none', not {reduction!r}")


def cross_entropy(logits: Tensor, target: Any, reduction: str = "mean") -> Tensor:
    """Softmax and negative log likelihood. logits [..., classes], target class numbers [...].

    Example: ``cross_entropy(model(x), y)``
    """
    shape = np.shape(getattr(target, "data", target))
    if shape != logits.shape[:-1]:
        raise ValueError(f"target has shape {shape}, logits {logits.shape} need {logits.shape[:-1]}")
    try:
        classes = as_ids(target, logits.shape[-1])
    except ValueError:
        raise ValueError(f"every target class must be a whole number below {logits.shape[-1]}") from None
    logs = log_softmax(logits, -1)
    place = np.indices(classes.shape, sparse=True)
    return _reduce(-logs[(*place, classes)], reduction)


def _same_shape(prediction: Tensor, target: Any) -> Tensor:
    target = as_tensor(target, prediction)
    if target.shape != prediction.shape:
        raise ValueError(f"target has shape {target.shape}, the prediction has shape {prediction.shape}")
    return target


def mse_loss(prediction: Tensor, target: Any, reduction: str = "mean") -> Tensor:
    """(prediction - target) squared."""
    difference = prediction - _same_shape(prediction, target)
    return _reduce(difference * difference, reduction)


def bce_with_logits(logits: Tensor, target: Any, reduction: str = "mean") -> Tensor:
    """Binary cross entropy on raw scores, stable for large scores. target values in [0, 1]."""
    wanted = _same_shape(logits, target).data
    z = logits.data
    values = np.maximum(z, 0) - z * wanted + np.log1p(np.exp(-np.abs(z)))

    def backward(g: np.ndarray) -> tuple[np.ndarray]:
        return (g * (ops.sigmoid_array(z) - wanted),)

    return _reduce(Tensor.from_op(values, (logits,), backward), reduction)
