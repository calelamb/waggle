"""Learning on the device, seen from the exporter (DESIGN.md, section 11): which layers, their int8 weights,
and the integer steps that stand for the float learning rate.

With s_x, s_w the scales of a layer's input and weights and G the scale of its gradient (real = G * g / 127):
    w_mult / 2^w_shift = lr * 256 * G * s_x / (127 * s_w)
    b_mult / 2^b_shift = lr * G / (127 * s_x * s_w)
G is 1 for the last layer. The gradient handed to the layer before is g' = h * back_mult / 2^back_shift with
h = W^T g, so there G = s_w * G_after * 2^back_shift / back_mult.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from waggle import nn
from waggle.quant.formats import quantize_weight

from .graph import RELU, DType, LearnRecord, Op
from .learn_checks import MAX_LEARN
from .lower_scale import ExportError

if TYPE_CHECKING:
    from .lower_builder import GraphWriter, Record, Value
    from .lower_trace import Lowering

_TYPICAL = 32          # the size the handed-back gradient should typically have
_SMALLEST_RMS = 16     # so that a head that starts at zero still hands a usable gradient back
# Calibration only sees what the model does today, and a head that starts at zero does nothing. So there
# is a smallest range: real weights of 4 / sqrt(inputs), real logits of 8, each before the headroom.
_WEIGHT_FLOOR = 4.0
_LOGIT_FLOOR = 8.0
_MAX_STEP_SHIFT, _MAX_BACK_SHIFT = 15, 22


@dataclass(frozen=True)
class Learn:
    """Which nn.Linear layers learn on the device (names as in model.named_modules()) and the float rate.

    headroom: int8 weights (and the logits) get this much room to grow before they are cut off, on top of
    a smallest range for both.
    Example: ``wg.export.Learn(["head"], lr=0.05)``
    """

    layers: tuple[str, ...]
    lr: float
    headroom: float = 2.0

    def __post_init__(self) -> None:
        names = (self.layers,) if isinstance(self.layers, str) else tuple(self.layers)
        object.__setattr__(self, "layers", names)
        if not 1 <= len(names) <= MAX_LEARN or len(set(names)) != len(names):
            raise ExportError(f"Learn takes 1 to {MAX_LEARN} different layer names, got {list(names)}")
        if not (np.isfinite(self.lr) and self.lr > 0):
            raise ExportError(f"the learning rate has to be a positive number, not {self.lr}")
        if not (np.isfinite(self.headroom) and self.headroom >= 1):
            raise ExportError(f"headroom has to be at least 1, not {self.headroom}")


@dataclass(frozen=True)
class Trained:
    """What the steps of one trainable layer are computed from."""

    name: str
    input_scale: float
    weight_scale: float


def trainable_modules(model: nn.Module, learn: Learn | None) -> dict[int, str]:
    """{id(module): name} of the layers that are to learn."""
    if learn is None:
        return {}
    modules = dict(model.named_modules())
    for name in learn.layers:
        module = modules.get(name)
        if module is None:
            raise ExportError(f"Learn: the model has no layer '{name}'")
        if not isinstance(module, nn.Linear) or type(module).forward is not nn.Linear.forward:
            raise ExportError(f"Learn: '{name}' is a {type(module).__name__}, only nn.Linear layers can learn")
    return {id(modules[name]): name for name in learn.layers}


def _weights(module: nn.Module, v: Value, headroom: float, where: str) -> tuple[np.ndarray, np.ndarray, float]:
    """int8 weights and bias whose scale leaves room to grow. A head of zeros still gets a sensible scale."""
    from .lower_layers import coarsened

    values = np.asarray(module.weight.data, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ExportError(f"{where}: a weight contains NaN or infinity")
    _, scale = quantize_weight(values, "int8")
    largest = scale * 127 if values.any() else 0.0
    scale = max(largest, _WEIGHT_FLOOR / np.sqrt(values.shape[1])) * headroom / 127
    q = np.clip(np.rint(values / scale), -127, 127).astype(np.int64)
    bias = np.zeros(len(values)) if module.bias is None else module.bias.data
    q, b, scale = coarsened(values, bias, v.scale, q, scale, "int8", where)
    return q, b, scale


def trainable_linear(g: Lowering, module: nn.Linear, v: Value, where: str) -> Value:
    """LINEAR with a 1-D input, int8 weights whatever the model was prepared with, and always a bias."""
    name = g.trainable[id(module)]
    if len(v.shape) != 1 or v.dtype != DType.I8 or v.deferred:
        raise ExportError(f"{where}: a layer that learns reads a 1-D int8 input, this one gets {v.shape}")
    q, b, scale = _weights(module, v, g.learn.headroom, where)
    inputs = [v, g.writer.constant(DType.I8, q, scale), g.writer.constant(DType.I24, b, v.scale * scale)]
    out_scale = g.scale_of(module, "output")
    if out_scale is not None:  # no ReLU decides it: most likely the logits, which learning lets grow
        out_scale = max(out_scale * g.learn.headroom, _LOGIT_FLOOR / 127)
    out = g.writer.emit(Op.LINEAR, inputs, (module.out_features,), where, out_scale, [v.scale * scale])
    g.writer.mark_trainable(Trained(name, v.scale, scale))
    return out


def _chain(writer: GraphWriter, records: Sequence[Record], outputs: Sequence[int], learn: Learn) -> list[int]:
    """The places of the trainable operations, after checking that they form the end of the network."""
    places = [i for i, r in enumerate(records) if r.learn is not None]
    names = [records[i].learn.name for i in places]
    if sorted(names) != sorted(learn.layers):
        raise ExportError(f"Learn: every layer has to run exactly once as a layer of its own; "
                          f"asked for {list(learn.layers)}, found {names}")
    for before, after in zip(places, places[1:]):
        first, second = records[before], records[after]
        if second.inputs[0] != first.output:
            raise ExportError(f"Learn: '{second.learn.name}' does not read '{first.learn.name}' directly; "
                              "only a ReLU may sit between layers that learn")
        out = writer.tensors[second.output].shape[0]
        if out > 256:
            raise ExportError(f"Learn: '{second.learn.name}' hands a gradient back, so it may have at most "
                              f"256 outputs, not {out}")
    last = records[places[-1]]
    is_logits = last.output in outputs or any(r.code == Op.ARGMAX and r.inputs[0] == last.output for r in records)
    if not is_logits or last.flags & RELU:
        raise ExportError(f"Learn: '{last.learn.name}' is not at the end: its output has to be the logits "
                          "(the output of the model, or what argmax reads), with no activation behind it")
    return places


def _step(value: float, what: str) -> tuple[int, int]:
    """(mult, shift) with mult / 2^shift close to value."""
    smallest, largest = 1 / (1 << _MAX_STEP_SHIFT), 255 / 2
    if not smallest <= value <= largest:
        raise ExportError(f"Learn: the {what} step would be {value:.3g} integer steps, only {smallest:.3g} to "
                          f"{largest} can be written; change lr")
    shift = next(s for s in range(_MAX_STEP_SHIFT, 0, -1) if round(value * (1 << s)) <= 255)
    return round(value * (1 << shift)), shift


def _back(weights: np.ndarray, is_last: bool) -> tuple[int, int]:
    """(back_mult, back_shift) that make g' typically about 32, judged from the weights.

    At the logits two classes usually carry the gradient (+127 and -127); further back every entry of g is
    about 32. h then is about rms(W) times the length of g.
    """
    rms = max(float(np.sqrt(np.mean(np.square(weights.astype(np.float64))))), _SMALLEST_RMS)
    length = 127 * np.sqrt(2) if is_last else _TYPICAL * np.sqrt(weights.shape[0])
    factor = _TYPICAL / (rms * length)
    for shift in range(_MAX_BACK_SHIFT, 0, -1):
        if round(factor * (1 << shift)) <= 255:
            return max(1, round(factor * (1 << shift))), shift
    return 255, 1


def _table(writer: GraphWriter, output: int) -> int:
    """exp(-d * scale of the logits) for d = 0..255, the largest being 255."""
    scale = writer.tensors[output].scale
    return writer.constant(DType.U8, np.rint(255 * np.exp(-np.arange(256) * scale)).astype(np.int64))


def learn_records(
    writer: GraphWriter, records: Sequence[Record], outputs: Sequence[int], learn: Learn | None,
) -> list[LearnRecord]:
    """The learn records of a finished graph; `table` is still a tensor number of the writer."""
    if learn is None:
        return []
    places = _chain(writer, records, outputs, learn)
    made: list[LearnRecord] = []
    gradient_scale = 1.0
    for k in range(len(places) - 1, -1, -1):
        record, info = records[places[k]], records[places[k]].learn
        is_last = k == len(places) - 1
        rate = learn.lr * gradient_scale / 127
        w_mult, w_shift = _step(rate * 256 * info.input_scale / info.weight_scale, f"weight ('{info.name}')")
        b_mult, b_shift = _step(rate / (info.input_scale * info.weight_scale), f"bias ('{info.name}')")
        table = _table(writer, record.output) if is_last else 0xFFFF
        back_mult, back_shift = _back(writer.values[record.inputs[1]], is_last) if k else (0, 0)
        made.insert(0, LearnRecord(places[k], table, w_mult, w_shift, b_mult, b_shift, back_mult, back_shift))
        if k:
            gradient_scale *= info.weight_scale * (1 << back_shift) / back_mult
    return made


__all__ = ["Learn", "Trained", "learn_records", "trainable_linear", "trainable_modules"]
