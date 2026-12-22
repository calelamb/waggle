"""Saving and loading weights as .npz files, without pickle."""
from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

import numpy as np

_RESERVED = ("file", "allow_pickle")


def save(obj: Any, path: str | os.PathLike[str]) -> None:
    """Write a Module or a state dict (name to array) to exactly this path.

    Example: ``wg.save(model, "digits.npz")``
    """
    state = obj.state_dict() if hasattr(obj, "state_dict") else obj
    if not isinstance(state, Mapping):
        raise TypeError(f"save needs a Module or a state dict, not {type(obj).__name__}")
    arrays = {name: np.asarray(getattr(value, "data", value)) for name, value in state.items()}
    for name, array in arrays.items():
        if name in _RESERVED:
            raise ValueError(f"{name!r} cannot be used as a name in a saved file")
        if array.dtype == object:
            raise TypeError(f"{name!r} is not an array of numbers")
    with open(path, "wb") as handle:
        np.savez(handle, **arrays)


def load(path: str | os.PathLike[str]) -> dict[str, np.ndarray]:
    """Read a state dict written by save.

    Example: ``model.load_state_dict(wg.load("digits.npz"))``
    """
    with np.load(path, allow_pickle=False) as stored:
        return {name: stored[name] for name in stored.files}
