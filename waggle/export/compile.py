"""compile: from a prepared and calibrated model to a Program in whole numbers.

>>> program = wg.export.compile(small, example=x[:1])

The example has a batch in front; the program runs one example at a time. A model with an RNN or GRU
becomes a step program: its input has no time, one call is one moment, and reset() starts anew.
"""
from __future__ import annotations

import copy
from typing import Any

import numpy as np

from waggle import nn
from waggle.quant.prepare import InputHook
from waggle.tensor import Tensor, no_grad

from .graph import DType, Program
from .lower_learn import Learn
from .lower_scale import ExportError
from .lower_trace import RECURRENT, Lowering


def _inputs(g: Lowering, hook: InputHook, args: list[np.ndarray], recurrent: bool) -> None:
    """One program input for each example argument, without batch (and without time for a step program)."""
    for position, array in enumerate(args):
        if array.ndim < 2:
            raise ExportError(f"{g.name}: the example needs a batch in front, its shape is {array.shape}")
        shape = array.shape[2:] or (1,) if recurrent else array.shape[1:]
        tensor = Tensor(array)
        if hook.is_ids(array):
            if array.min() < 0 or array.max() > 255:
                raise ExportError(f"{g.name}: ids are bytes, 0 to 255")
            g.register(tensor, g.writer.input(DType.U8, shape, 1.0))
        else:
            observer = hook.hook.observers.get(f"input{position}")
            if observer is None or observer.scale is None:
                raise ExportError(f"{g.name}: no range for input {position}. Run wg.quant.calibrate first")
            g.register(tensor, g.writer.input(DType.I8, shape, observer.scale))
        args[position] = tensor


def compile(
    model: nn.Module, example: Any, name: str = "model", argmax: bool = False, learn: Learn | None = None,
) -> Program:
    """The integer program of a model made by wg.quant.prepare and measured by wg.quant.calibrate.

    example: one input with a batch in front (a tuple for several inputs). name: used in error messages.
    argmax: end with ARGMAX, so the program answers with class numbers.
    learn: which nn.Linear layers at the end go on learning on the device, and how fast.
    """
    entry = vars(model).get("forward")
    if not isinstance(entry, InputHook):
        raise ExportError(f"{name}: compile needs a model from wg.quant.prepare, calibrated on real data")
    frozen = copy.deepcopy(model)
    hook = vars(frozen).pop("forward")
    frozen.eval()
    for module in frozen.modules():
        if hasattr(vars(module).get("observe"), "frozen"):
            module.observe.frozen = True
    g = Lowering(frozen, name, learn)
    examples = example if isinstance(example, tuple) else (example,)
    args: list[Any] = [np.array(getattr(a, "data", a), dtype=np.float32) for a in examples]
    _inputs(g, hook, args, any(isinstance(m, RECURRENT) for m in frozen.modules()))
    with no_grad():
        result = g.trace(frozen, tuple(args))
    parts = result if isinstance(result, tuple) else (result,)
    outputs = list({v.tensor: v for v in (g.lookup(frozen, p) for p in parts)}.values())
    if argmax:
        outputs = [g.argmax(v) for v in outputs]
    return g.writer.finish(outputs, learn)
