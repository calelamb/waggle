"""Tensor: a NumPy array that remembers how it was made, so that gradients can flow back."""
from __future__ import annotations

import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import ContextDecorator
from typing import Any

import numpy as np

BackwardFn = Callable[[np.ndarray], Sequence["np.ndarray | None"]]

_mode = threading.local()
_rng = np.random.default_rng()


def is_grad_enabled() -> bool:
    """False inside ``with wg.no_grad():``."""
    return getattr(_mode, "enabled", True)


class no_grad(ContextDecorator):
    """Do not record operations. Works as ``with no_grad():`` and as ``@no_grad()``."""

    def __enter__(self) -> None:
        stack = getattr(_mode, "stack", ())
        _mode.stack = (*stack, is_grad_enabled())
        _mode.enabled = False

    def __exit__(self, *exc: object) -> None:
        _mode.enabled = _mode.stack[-1]
        _mode.stack = _mode.stack[:-1]


def manual_seed(seed: int) -> None:
    """Make everything random in waggle repeat. Example: ``wg.manual_seed(0)``."""
    global _rng
    _rng = np.random.default_rng(seed)


def generator() -> np.random.Generator:
    """The random generator that initialisation, Dropout and randn draw from."""
    return _rng


class Tensor:
    """An array with an optional gradient. float32 unless a dtype is asked for.

    Example: ``x = Tensor([[1.0, 2.0]], requires_grad=True); (x @ x.T).sum().backward()``
    """

    __array_ufunc__ = None  # so that ndarray * Tensor comes to Tensor.__rmul__

    def __init__(self, data: Any, requires_grad: bool = False, dtype: Any = np.float32) -> None:
        if isinstance(data, Tensor):
            data = data.data
        array = np.array(data, dtype=dtype)
        if not np.issubdtype(array.dtype, np.floating):
            raise TypeError(f"a Tensor holds floating point numbers, not {array.dtype}")
        self.data: np.ndarray = array
        self.requires_grad = bool(requires_grad)
        self.grad: np.ndarray | None = None
        self._parents: tuple[Tensor, ...] = ()
        self._backward: BackwardFn | None = None

    @classmethod
    def from_op(cls, data: np.ndarray, parents: Sequence[Tensor], backward: BackwardFn) -> Tensor:
        """The result of an operation. backward maps the output gradient to one gradient per parent."""
        out = cls.__new__(cls)
        out.data = np.asarray(data)
        out.requires_grad = is_grad_enabled() and any(p.requires_grad for p in parents)
        out.grad = None
        out._parents = tuple(parents) if out.requires_grad else ()
        out._backward = backward if out.requires_grad else None
        return out

    # ---- backward ----

    def backward(self, gradient: Any = None) -> None:
        """Add d(self)/d(leaf) into .grad of every leaf that requires it."""
        if not self.requires_grad:
            raise RuntimeError("backward() on a tensor that does not have requires_grad")
        if gradient is None:
            if self.data.size != 1:
                raise RuntimeError(f"backward() without a gradient needs a scalar, this has shape {self.shape}")
            seed = np.ones_like(self.data)
        else:
            seed = np.array(getattr(gradient, "data", gradient), dtype=self.data.dtype)
            if seed.shape != self.shape:
                raise ValueError(f"gradient has shape {seed.shape}, the tensor has shape {self.shape}")
        self._propagate(seed)

    def _propagate(self, seed: np.ndarray) -> None:
        pending: dict[int, np.ndarray] = {id(self): seed}
        for node in reversed(self._topological_order()):
            grad = pending.pop(id(node), None)
            if grad is None:
                continue
            if node._backward is None:
                node.grad = np.array(grad, dtype=node.data.dtype) if node.grad is None else node.grad + grad
                continue
            for parent, part in zip(node._parents, node._backward(grad), strict=True):
                if part is None or not parent.requires_grad:
                    continue
                key = id(parent)
                pending[key] = part if key not in pending else pending[key] + part

    def _topological_order(self) -> list[Tensor]:
        """Parents before children, found with an explicit stack."""
        order: list[Tensor] = []
        seen: set[int] = set()
        stack: list[tuple[Tensor, bool]] = [(self, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                order.append(node)
            elif id(node) not in seen:
                seen.add(id(node))
                stack.append((node, True))
                stack.extend((parent, False) for parent in node._parents if parent.requires_grad)
        return order

    # ---- looking at it ----

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def size(self) -> int:
        return self.data.size

    @property
    def dtype(self) -> np.dtype:
        return self.data.dtype

    def item(self) -> float:
        if self.data.size != 1:
            raise ValueError(f"item() needs exactly one value, the shape is {self.shape}")
        return float(self.data.reshape(()))

    def numpy(self) -> np.ndarray:
        """A copy of the values."""
        return self.data.copy()

    def detach(self) -> Tensor:
        """The same values without history."""
        return Tensor(self.data, dtype=self.data.dtype)

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray:
        return np.array(self.data, dtype=dtype, copy=True)

    def __len__(self) -> int:
        return len(self.data)

    def __iter__(self) -> Iterator[Tensor]:
        return (self[i] for i in range(len(self)))

    def __repr__(self) -> str:
        flag = ", requires_grad=True" if self.requires_grad else ""
        return f"Tensor({np.array2string(self.data, separator=', ', prefix='Tensor(')}{flag})"

    # ---- operations (the work is done in waggle.ops) ----

    def __add__(self, other: Any) -> Tensor:
        return ops.add(self, other)

    def __radd__(self, other: Any) -> Tensor:
        return ops.add(other, self)

    def __sub__(self, other: Any) -> Tensor:
        return ops.sub(self, other)

    def __rsub__(self, other: Any) -> Tensor:
        return ops.sub(other, self)

    def __mul__(self, other: Any) -> Tensor:
        return ops.mul(self, other)

    def __rmul__(self, other: Any) -> Tensor:
        return ops.mul(other, self)

    def __truediv__(self, other: Any) -> Tensor:
        return ops.div(self, other)

    def __rtruediv__(self, other: Any) -> Tensor:
        return ops.div(other, self)

    def __pow__(self, other: Any) -> Tensor:
        return ops.power(self, other)

    def __rpow__(self, other: Any) -> Tensor:
        return ops.power(other, self)

    def __neg__(self) -> Tensor:
        return ops.mul(self, -1.0)

    def __matmul__(self, other: Any) -> Tensor:
        return ops.matmul(self, other)

    def __rmatmul__(self, other: Any) -> Tensor:
        return ops.matmul(other, self)

    def __getitem__(self, key: Any) -> Tensor:
        return ops.index(self, key)

    def matmul(self, other: Any) -> Tensor:
        return ops.matmul(self, other)

    def exp(self) -> Tensor:
        return ops.exp(self)

    def log(self) -> Tensor:
        return ops.log(self)

    def sqrt(self) -> Tensor:
        return ops.power(self, 0.5)

    def abs(self) -> Tensor:
        return ops.absolute(self)

    def tanh(self) -> Tensor:
        return ops.tanh(self)

    def sigmoid(self) -> Tensor:
        return ops.sigmoid(self)

    def relu(self) -> Tensor:
        return ops.relu(self)

    def clip(self, low: float | None = None, high: float | None = None) -> Tensor:
        return ops.clip(self, low, high)

    def sum(self, dim: int | tuple[int, ...] | None = None, keepdim: bool = False) -> Tensor:
        return ops.total(self, dim, keepdim)

    def mean(self, dim: int | tuple[int, ...] | None = None, keepdim: bool = False) -> Tensor:
        return ops.mean(self, dim, keepdim)

    def max(self, dim: int | None = None, keepdim: bool = False) -> Tensor:
        """Largest values (no indices, see argmax). The gradient goes to the first largest."""
        return ops.amax(self, dim, keepdim)

    def argmax(self, dim: int | None = None) -> np.ndarray:
        return self.data.argmax(axis=dim)

    def softmax(self, dim: int = -1) -> Tensor:
        return ops.softmax(self, dim)

    def log_softmax(self, dim: int = -1) -> Tensor:
        return ops.log_softmax(self, dim)

    def reshape(self, *shape: Any) -> Tensor:
        return ops.reshape(self, shape[0] if len(shape) == 1 and np.ndim(shape[0]) else shape)

    def transpose(self, dim0: int = -2, dim1: int = -1) -> Tensor:
        return ops.transpose(self, dim0, dim1)

    def permute(self, *dims: int) -> Tensor:
        return ops.permute(self, dims)

    @property
    def T(self) -> Tensor:
        """The last two dimensions swapped."""
        return ops.transpose(self, -2, -1)


def zeros(*shape: int) -> Tensor:
    return Tensor(np.zeros(shape, dtype=np.float32))


def ones(*shape: int) -> Tensor:
    return Tensor(np.ones(shape, dtype=np.float32))


def rand(*shape: int) -> Tensor:
    """Uniform in [0, 1)."""
    return Tensor(_rng.random(shape, dtype=np.float32))


def randn(*shape: int) -> Tensor:
    """Normal with mean 0 and deviation 1."""
    return Tensor(_rng.standard_normal(shape, dtype=np.float32))


from waggle import ops  # noqa: E402  (ops needs Tensor, so it is imported last)
