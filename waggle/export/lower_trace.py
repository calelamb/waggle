"""Finds out what a model does by running it with the example and writing down every layer it calls.

A module with a forward of its own may call layers in any order. Math of its own between the layers is
not seen; then the module needs `export_steps(g, *values)`, which says the same with the methods of `g`.
"""
from __future__ import annotations

from typing import Any

from waggle import nn
from waggle.quant.prepare import ActivationHook
from waggle.tensor import Tensor

from .lower_attention import self_attention
from .lower_builder import GraphWriter, Value
from .lower_layers import activation, conv, dropout, embedding, embedding_sum, flatten, linear, pool
from .lower_learn import Learn, trainable_modules
from .lower_ops import MathOps
from .lower_recurrent import gru, rnn
from .lower_scale import ExportError

LOWERINGS = {
    nn.Linear: linear, nn.Conv2d: conv, nn.DepthwiseConv2d: conv, nn.MaxPool2d: pool, nn.AvgPool2d: pool,
    nn.Embedding: embedding, nn.EmbeddingSum: embedding_sum, nn.Flatten: flatten, nn.Dropout: dropout,
    nn.ReLU: activation, nn.Tanh: activation, nn.Sigmoid: activation, nn.GELU: activation,
    nn.HardTanh: activation, nn.RNN: rnn, nn.GRU: gru, nn.SelfAttention: self_attention,
}
RECURRENT = (nn.RNN, nn.GRU)


def lowering_of(module: nn.Module):
    """The lowering of the class whose forward this module uses, or None."""
    for kind, lowering in LOWERINGS.items():
        if isinstance(module, kind) and type(module).forward is kind.forward:
            return lowering
    return None


class _Recorder:
    """Stands in for the forward of a child while its parent runs."""

    def __init__(self, tracer: "Lowering", module: nn.Module) -> None:
        self.tracer, self.module = tracer, module

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if kwargs or (isinstance(self.module, RECURRENT) and len(args) > 1):
            raise ExportError(f"{self.tracer.where(self.module)}: call it with its input only; "
                              "the program keeps the state by itself")
        return self.tracer.trace(self.module, args)


class Lowering(MathOps):
    """The object that `export_steps` gets as `g`."""

    def __init__(self, model: nn.Module, name: str, learn: Learn | None = None) -> None:
        self.learn = learn
        self.trainable = trainable_modules(model, learn)
        self.writer = GraphWriter()
        self.name = name
        self.names = {id(m): n for n, m in model.named_modules()}
        self.known: dict[int, tuple[Tensor, Value]] = {}
        self.used_state: set[int] = set()

    def where(self, module: nn.Module) -> str:
        name = self.names.get(id(module), "")
        return f"{type(module).__name__} '{name}'" if name else f"{type(module).__name__} ({self.name})"

    def scale_of(self, module: nn.Module, name: str) -> float | None:
        """The calibrated scale of module.observe(name, ...); None if a ReLU behind it decides."""
        hook = vars(module).get("observe")
        if not isinstance(hook, ActivationHook):
            raise ExportError(f"{self.where(module)}: not prepared. Call wg.quant.prepare and calibrate first")
        if name in hook.muted:
            return None
        observer = hook.observers.get(name)
        if observer is None or observer.scale is None:
            raise ExportError(f"{self.where(module)}: no range for '{name}'. Run wg.quant.calibrate first")
        return observer.scale

    def call(self, module: nn.Module, *values: Value) -> Any:
        """Write down one layer (or a module with export_steps) applied to values."""
        if isinstance(module, RECURRENT):
            if id(module) in self.used_state:
                raise ExportError(f"{self.where(module)}: a recurrent layer can be called once per step only")
            self.used_state.add(id(module))
        steps = getattr(module, "export_steps", None)
        if steps is not None:
            return steps(self, *values)
        lowering = lowering_of(module)
        if lowering is None:
            raise ExportError(f"{self.where(module)}: can't be exported from inside export_steps; "
                              "it has no row in the table of operations and no export_steps of its own")
        if len(values) != 1:
            raise ExportError(f"{self.where(module)}: takes one input")
        return lowering(self, module, values[0], self.where(module))

    def lookup(self, module: nn.Module, tensor: Any) -> Value:
        entry = self.known.get(id(tensor))
        if entry is None:
            raise ExportError(
                f"{self.where(module)}: gets something that no layer made: the model does math of its own "
                "between layers, which tracing can't see. Give the module a method export_steps(g, *values) "
                "that says it with g.call, g.add, g.mul, g.concat, g.relu, g.tanh, g.apply or g.reshape.")
        return entry[1]

    def register(self, tensors: Any, values: Any) -> None:
        many = isinstance(tensors, tuple)
        parts = values if isinstance(values, tuple) else (values,) * (len(tensors) if many else 1)
        for tensor, value in zip(tensors if many else (tensors,), parts, strict=True):
            self.known[id(tensor)] = (tensor, value)

    def trace(self, module: nn.Module, args: tuple[Any, ...]) -> Any:
        """Run module.forward with the example, write down what happens, return its float result."""
        forward = type(module).forward
        if getattr(module, "export_steps", None) is not None or lowering_of(module) is not None:
            values = [self.lookup(module, a) for a in args]
            written = self.call(module, *values)
            result = forward(module, *args)
            self.register(result, written)
            return result
        return self._trace_inside(module, args)

    def _trace_inside(self, module: nn.Module, args: tuple[Any, ...]) -> Any:
        children = list(dict.fromkeys(module.children()))
        if not children:
            raise ExportError(f"{self.where(module)}: has no row in the table of operations; "
                              "give it a method export_steps(g, *values)")
        saved = [(child, vars(child).get("forward")) for child in children]
        for child in children:
            child.forward = _Recorder(self, child)
        try:
            result = type(module).forward(module, *args)
        finally:
            for child, before in saved:
                if before is None:
                    vars(child).pop("forward", None)
                else:
                    child.forward = before
        for part in result if isinstance(result, tuple) else (result,):
            self.lookup(module, part)
        return result
