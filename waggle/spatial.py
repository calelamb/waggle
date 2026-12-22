"""Convolution and pooling on images [batch, height, width, channels], without loops over pixels."""
from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from waggle.tensor import Tensor


def _windows(x: np.ndarray, kernel: tuple[int, int], stride: int, padding: int) -> np.ndarray:
    """All places of the kernel, shape [batch, out_h, out_w, channels, kh, kw]."""
    if x.ndim != 4:
        raise ValueError(f"images must be [batch, height, width, channels], not {x.shape}")
    if stride < 1 or padding < 0 or min(kernel) < 1:
        raise ValueError(f"bad kernel {kernel}, stride {stride} or padding {padding}")
    edge = (padding, padding)
    padded = np.pad(x, ((0, 0), edge, edge, (0, 0))) if padding else x
    if padded.shape[1] < kernel[0] or padded.shape[2] < kernel[1]:
        raise ValueError(f"the kernel {kernel} is larger than the picture {padded.shape[1:3]}")
    return sliding_window_view(padded, kernel, axis=(1, 2))[:, ::stride, ::stride]


def _scatter(
    shape: tuple[int, ...], out_size: tuple[int, int], kernel: tuple[int, int], stride: int, padding: int,
) -> Iterator[tuple[int, int, tuple[slice, ...]]]:
    """For every place (i, j) inside the kernel: which input pixels of the padded picture it reads."""
    for i in range(kernel[0]):
        for j in range(kernel[1]):
            rows = slice(i, i + stride * out_size[0], stride)
            cols = slice(j, j + stride * out_size[1], stride)
            yield i, j, (slice(None), rows, cols, slice(None))


def _unpad(grad: np.ndarray, padding: int) -> np.ndarray:
    return grad[:, padding:-padding, padding:-padding, :] if padding else grad


def _padded_zeros(x: np.ndarray, padding: int) -> np.ndarray:
    b, h, w, c = x.shape
    return np.zeros((b, h + 2 * padding, w + 2 * padding, c), dtype=x.dtype)


def _convolve(
    x: Tensor, weight: Tensor, bias: Tensor | None, stride: int, padding: int, depthwise: bool,
) -> Tensor:
    kernel = weight.shape[1:3]
    windows = _windows(x.data, kernel, stride, padding)
    forward, to_weight, to_pixel = (
        ("bhwcij,cij->bhwc", "bhwc,bhwcij->cij", "bhwc,c->bhwc") if depthwise
        else ("bhwcij,oijc->bhwo", "bhwo,bhwcij->oijc", "bhwo,oc->bhwc")
    )
    out = np.einsum(forward, windows, weight.data, optimize=True)
    if bias is not None:
        out = out + bias.data

    def backward(g: np.ndarray) -> tuple[np.ndarray | None, ...]:
        grad_weight = np.einsum(to_weight, g, windows, optimize=True)
        grad_x = _padded_zeros(x.data, padding)
        for i, j, place in _scatter(x.shape, g.shape[1:3], kernel, stride, padding):
            slab = weight.data[:, i, j] if depthwise else weight.data[:, i, j, :]
            grad_x[place] += np.einsum(to_pixel, g, slab, optimize=True)
        grads = (_unpad(grad_x, padding), grad_weight)
        return grads if bias is None else (*grads, g.sum(axis=(0, 1, 2)))

    parents = (x, weight) if bias is None else (x, weight, bias)
    return Tensor.from_op(out, parents, backward)


def conv2d(x: Tensor, weight: Tensor, bias: Tensor | None = None, stride: int = 1, padding: int = 0) -> Tensor:
    """x [b, h, w, c] with weight [out, kh, kw, c]; outside the picture counts as 0."""
    if x.ndim != 4 or x.shape[3] != weight.shape[3]:
        raise ValueError(f"Conv2d expects [batch, height, width, {weight.shape[3]}], not {x.shape}")
    return _convolve(x, weight, bias, stride, padding, depthwise=False)


def depthwise_conv2d(
    x: Tensor, weight: Tensor, bias: Tensor | None = None, stride: int = 1, padding: int = 0,
) -> Tensor:
    """x [b, h, w, c] with weight [c, kh, kw]: each channel has its own kernel."""
    if x.ndim != 4 or x.shape[3] != weight.shape[0]:
        raise ValueError(f"DepthwiseConv2d expects [batch, height, width, {weight.shape[0]}], not {x.shape}")
    return _convolve(x, weight, bias, stride, padding, depthwise=True)


def max_pool2d(x: Tensor, size: int, stride: int | None = None) -> Tensor:
    """The largest value in each size x size square; the gradient goes to the first largest."""
    stride = size if stride is None else stride
    windows = _windows(x.data, (size, size), stride, 0)
    flat = windows.reshape(*windows.shape[:4], size * size)
    winner = flat.argmax(axis=-1)
    out = flat.max(axis=-1)

    def backward(g: np.ndarray) -> tuple[np.ndarray]:
        grad = np.zeros_like(x.data)
        for i, j, place in _scatter(x.shape, g.shape[1:3], (size, size), stride, 0):
            grad[place] += g * (winner == i * size + j)
        return (grad,)

    return Tensor.from_op(out, (x,), backward)


def avg_pool2d(x: Tensor, size: int, stride: int | None = None) -> Tensor:
    """The mean of each size x size square."""
    stride = size if stride is None else stride
    out = _windows(x.data, (size, size), stride, 0).mean(axis=(-1, -2))

    def backward(g: np.ndarray) -> tuple[np.ndarray]:
        grad = np.zeros_like(x.data)
        share = g / (size * size)
        for _, _, place in _scatter(x.shape, g.shape[1:3], (size, size), stride, 0):
            grad[place] += share
        return (grad,)

    return Tensor.from_op(out, (x,), backward)
