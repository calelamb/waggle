"""RNN and GRU as step programs: one call is one time step, the state stays between calls."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from waggle import nn

from .graph import DType, Kind, Op
from .lower_builder import Value
from .lower_layers import weighted
from .lower_scale import ExportError

if TYPE_CHECKING:
    from .lower_trace import Lowering

STATE_SCALE = 1 / 127  # tanh, and mixtures of tanh results, stay within 1


def _start(g: Lowering, module: nn.Module, v: Value, where: str) -> tuple[Value, Value]:
    """The input of this step as [in], and the state."""
    if int(np.prod(v.shape)) != module.input_size or v.dtype != DType.I8:
        raise ExportError(f"{where}: one step takes {module.input_size} int8 values, gets {v.shape}")
    index = g.writer.tensor(DType.I8, (module.hidden_size,), Kind.STATE, STATE_SCALE)
    state = Value(index, (module.hidden_size,), STATE_SCALE, 127, DType.I8, Kind.STATE)
    return g.reshape(v, (module.input_size,)), state


def _part(g: Lowering, layer: nn.Linear, v: Value, rows: slice, size: int, where: str) -> Value:
    return weighted(g, layer, v, Op.LINEAR, (size,), where, g.scale_of(layer, "output"), rows)


def rnn(g: Lowering, module: nn.RNN, v: Value, where: str) -> Value:
    """h' = tanh(input(x) + hidden(h))."""
    x, state = _start(g, module, v, where)
    size = module.hidden_size
    a = _part(g, module.input, x, slice(None), size, f"{where}.input")
    b = _part(g, module.hidden, state, slice(None), size, f"{where}.hidden")
    # tanh of more than 4 is 1 to within one step, so the sum needs no more range than that.
    total = g.add(a, b, min(a.scale + b.scale, 4 / 127), f"{where} (sum)")
    g.tanh(total, f"{where} (tanh)", into=state)
    return state


def gru(g: Lowering, module: nn.GRU, v: Value, where: str) -> Value:
    """r, z = sigmoid(gates([x, h])); n = tanh(candidate([x, r h])); h' = (1 - z) h + z n."""
    x, state = _start(g, module, v, where)
    size = module.hidden_size
    scale = max(x.scale, STATE_SCALE)  # what CONCAT joins needs one scale
    x = g.requant(x, scale, f"{where} (x)")
    joined = g.concat([x, state], scale, f"{where} (x and h)")
    before = [_part(g, module.gates, joined, rows, size, f"{where}.gates")
              for rows in (slice(0, size), slice(size, 2 * size))]
    reset = g.sigmoid(before[0], f"{where} (reset)")
    update = g.sigmoid(before[1], f"{where} (update)")
    stay = g.apply(lambda t: 1 / (1 + np.exp(t)), before[1], STATE_SCALE, f"{where} (1 - update)")
    kept = g.mul(reset, state, scale, f"{where} (reset h)")
    second = g.concat([x, kept], scale, f"{where} (x and reset h)")
    new = g.tanh(_part(g, module.candidate, second, slice(None), size, f"{where}.candidate"), f"{where} (new)")
    old = g.mul(stay, state, STATE_SCALE, f"{where} (old part)")
    fresh = g.mul(update, new, STATE_SCALE, f"{where} (new part)")
    g.add(old, fresh, STATE_SCALE, f"{where} (new state)", into=state)
    return state
