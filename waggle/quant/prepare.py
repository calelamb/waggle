"""prepare, calibrate and freeze: hooks on a copy of the model.

The hooks are small objects, not closures, so that a deepcopy of a prepared model gets hooks of its own.
"""
from __future__ import annotations

import copy
from collections.abc import Iterable
from typing import Any

import numpy as np

from waggle import nn
from waggle.quant.fake import fake_activation, straight_through
from waggle.quant.formats import WEIGHT_LEVELS, quantize_weight
from waggle.quant.observers import FixedObserver, MovingMaxObserver, PercentileObserver, _Observer
from waggle.tensor import Tensor, no_grad

_WEIGHTED = (nn.Linear, nn.Conv2d, nn.DepthwiseConv2d)
_TABLES = (nn.Embedding, nn.EmbeddingSum)
# Layers whose results are the bytes they got, so there is nothing to round.
_SILENT = (nn.Embedding, nn.MaxPool2d, nn.Flatten, nn.Dropout, nn.Sequential)


class WeightHook:
    """Stands in for module.weight_for_use."""

    def __init__(self, module: nn.Module, kind: str) -> None:
        self.module, self.kind = module, kind

    def __call__(self) -> Tensor:
        values, scale = quantize_weight(self.module.weight.data, self.kind)
        return straight_through(self.module.weight, values * scale)


class ActivationHook:
    """Stands in for module.observe. One observer per name; a name in `muted` passes unchanged."""

    def __init__(self, module: nn.Module, make: _Observer) -> None:
        self.module, self.make = module, make
        self.observers: dict[str, _Observer] = {}
        self.muted: set[str] = set()
        self.frozen = False
        self.calibrating = False

    def observer(self, name: str) -> _Observer:
        if name not in self.observers:
            self.observers[name] = copy.copy(self.make)
        return self.observers[name]

    def __call__(self, name: str, tensor: Tensor) -> Tensor:
        if name in self.muted:
            return tensor
        observer = self.observer(name)
        if not self.frozen and (self.module.training or self.calibrating):
            observer.update(tensor.data)
        return tensor if observer.scale is None else fake_activation(tensor, observer.scale)


class InputHook:
    """Stands in for the forward of the whole model and rounds what goes in.

    In a model with an embedding, an input of whole numbers is a row of ids and stays as it is.
    """

    def __init__(self, model: nn.Module, hook: ActivationHook) -> None:
        self.model, self.hook = model, hook

    def is_ids(self, values: np.ndarray) -> bool:
        has_table = any(isinstance(m, _TABLES) for m in self.model.modules())
        return has_table and bool(np.array_equal(values, np.rint(values)))

    def _input(self, position: int, value: Any) -> Any:
        values = np.asarray(getattr(value, "data", value))
        if self.is_ids(values):
            return value
        tensor = value if isinstance(value, Tensor) else Tensor(values)
        return self.hook(f"input{position}", tensor)

    def __call__(self, *args: Any) -> Any:
        rounded = [self._input(i, a) for i, a in enumerate(args)]
        return type(self.model).forward(self.model, *rounded)


def _fixed_names(module: nn.Module) -> dict[str, float]:
    """Results whose range is known from the math."""
    if isinstance(module, (nn.Tanh, nn.Sigmoid)):
        return {"output": 1.0}
    if isinstance(module, nn.HardTanh):
        return {"output": max(abs(module.min_val), abs(module.max_val)) or 1.0}
    if isinstance(module, (nn.RNN, nn.GRU)):
        return dict.fromkeys(("state", "gates", "kept", "new"), 1.0)
    if isinstance(module, nn.SelfAttention):
        return {"attention": 1.0}
    return {}


def _activation_hook(module: nn.Module, make: _Observer) -> ActivationHook:
    hook = ActivationHook(module, make)
    for name, amax in _fixed_names(module).items():
        hook.observers[name] = FixedObserver(amax)
    if isinstance(module, _SILENT):
        hook.muted.add("output")
    if isinstance(module, nn.SelfAttention) and module.out is not None:
        hook.muted.add("output")  # these are the bytes of `out`, which rounds them itself
    return hook


def _mute_before_relu(model: nn.Module) -> None:
    """A ReLU becomes part of the layer in front of it, so only the result of the pair is rounded."""
    for module in model.modules():
        if not isinstance(module, nn.Sequential):
            continue
        layers = [m for m in module.children() if not isinstance(m, nn.Dropout)]
        for first, second in zip(layers, layers[1:]):
            if isinstance(second, nn.ReLU) and isinstance(first, (*_WEIGHTED, nn.AvgPool2d, nn.EmbeddingSum)):
                first.observe.muted.add("output")


def _make_observer(observer: str, percentile: float) -> _Observer:
    if observer == "max":
        return MovingMaxObserver()
    if observer == "percentile":
        return PercentileObserver(percentile)
    raise ValueError(f"observer must be 'max' or 'percentile', not {observer!r}")


def prepare(
    model: nn.Module, weights: str = "int8", keep: Iterable[str] = (), observer: str = "max",
    percentile: float = 99.9,
) -> nn.Module:
    """A deep copy of `model` that computes with rounded weights and activations.

    weights: "int8", "int4" or "ternary". keep: names (as in named_modules) of layers whose weights stay
    int8, often the first and the last. Embedding tables are always int8, the runtime reads no other.
    """
    if weights not in WEIGHT_LEVELS:
        raise ValueError(f"weights must be one of {', '.join(WEIGHT_LEVELS)}, not {weights!r}")
    make = _make_observer(observer, percentile)
    small = copy.deepcopy(model)
    keep = {keep} if isinstance(keep, str) else set(keep)
    unknown = keep - {name for name, _ in small.named_modules()}
    if unknown:
        raise ValueError(f"keep names no layer of this model: {sorted(unknown)}")
    for name, module in small.named_modules():
        module.observe = _activation_hook(module, make)
        if isinstance(module, _TABLES):
            module.weight_for_use = WeightHook(module, "int8")
        elif isinstance(module, _WEIGHTED):
            module.weight_for_use = WeightHook(module, "int8" if name in keep else weights)
    _mute_before_relu(small)
    small.forward = InputHook(small, ActivationHook(small, make))
    return small


def _hooks(model: nn.Module) -> list[ActivationHook]:
    found = [m.observe for m in model.modules() if isinstance(vars(m).get("observe"), ActivationHook)]
    entry = vars(model).get("forward")
    if not isinstance(entry, InputHook):
        raise ValueError("this model was not made by wg.quant.prepare")
    return [*found, entry.hook]


def calibrate(model: nn.Module, loader: Iterable[Any], batches: int | None = None) -> nn.Module:
    """Measure the ranges of all activations anew on the data of `loader`. Returns the model.

    The loader gives (input, target) pairs or plain inputs. The weights do not change.
    """
    hooks = _hooks(model)
    was_training = model.training
    for hook in hooks:
        hook.calibrating, hook.frozen = True, False
        for observer in hook.observers.values():
            observer.reset()
    model.eval()
    try:
        with no_grad():
            count = 0
            for batch in loader:
                if batches is not None and count >= batches:
                    break
                model(batch[0] if isinstance(batch, (tuple, list)) else batch)
                count += 1
        if not count:
            raise ValueError("calibrate got no data")
    finally:
        model.train(was_training)
        for hook in hooks:
            hook.calibrating = False
    return model


def freeze(model: nn.Module) -> nn.Module:
    """Keep the measured ranges as they are, also while training goes on. Returns the model."""
    for hook in _hooks(model):
        hook.frozen = True
    return model
