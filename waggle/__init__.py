"""Waggle: machine learning for very small computers.

>>> import waggle as wg
>>> x = wg.Tensor([1.0, 2.0], requires_grad=True)
>>> (x * x).sum().backward()
"""
from __future__ import annotations

import importlib
from types import ModuleType

from waggle import data, functional, nn, optim
from waggle.serialization import load, save
from waggle.tensor import (
    Tensor,
    generator,
    is_grad_enabled,
    manual_seed,
    no_grad,
    ones,
    rand,
    randn,
    zeros,
)

__version__ = "0.1.0"

_LAZY = ("quant", "export", "interp", "learn", "device", "fit", "prove")

__all__ = [
    "Tensor", "__version__", "data", "functional", "generator", "is_grad_enabled", "load", "manual_seed", "nn",
    "no_grad", "ones", "optim", "rand", "randn", "save", "zeros", *_LAZY,
]


def __getattr__(name: str) -> ModuleType:
    """Import the deployment subpackages on first use."""
    if name in _LAZY:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
