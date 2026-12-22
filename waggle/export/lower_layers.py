"""One function for each layer that has a row in the design's table of operations."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from waggle import nn
from waggle.quant.formats import quantize_weight
from waggle.quant.prepare import WeightHook

from .checks import ACTIVATION, SUM_LIMIT, row_bounds
from .graph import DType, Op
from .lower_builder import Value
from .lower_learn import trainable_linear
from .lower_scale import ExportError, prove, too_large

if TYPE_CHECKING:
    from .lower_trace import Lowering

_DTYPES = {"int8": DType.I8, "int4": DType.I4, "ternary": DType.T2}
# Below this, int8 weights would lose too much by being made coarser. int4 and ternary are never coarsened.
_INT8_FLOOR = 32


def _weight_kind(module: nn.Module, where: str) -> str:
    hook = vars(module).get("weight_for_use")
    if not isinstance(hook, WeightHook):
        raise ExportError(f"{where}: this model is not prepared. Call wg.quant.prepare and calibrate first")
    return hook.kind


def integer_bias(bias: np.ndarray | None, scale: float) -> np.ndarray | None:
    if bias is None:
        return None
    return np.rint(np.asarray(bias, dtype=np.float64) / scale).astype(np.int64)


def coarsened(
    values: np.ndarray, bias: np.ndarray | None, input_scale: float, q: np.ndarray, scale: float, kind: str,
    where: str,
) -> tuple[np.ndarray, np.ndarray | None, float]:
    """(weights, bias, weight scale) with a proof that no sum leaves 22 bits, whatever the input holds.

    `values` and `bias` are the float ones of these rows, `q` their int form at `scale`. int8 weights may
    get a coarser scale to fit; if that is not enough, this stops.
    """
    b = integer_bias(bias, input_scale * scale)
    worst = int(row_bounds(q, b).max())
    while worst > SUM_LIMIT:
        factor = worst / SUM_LIMIT * 1.001
        if kind != "int8" or np.abs(np.rint(values / (scale * factor))).max() < _INT8_FLOOR:
            inputs = int(np.prod(q.shape[1:]))
            raise too_large(where, worst, f"One output adds {inputs} products of {kind} weights. Use fewer inputs "
                            "per output (a narrower layer, a smaller kernel, pooling before it) or coarser weights.")
        scale *= factor
        q = np.clip(np.rint(values / scale), -127, 127).astype(np.int64)
        b = integer_bias(bias, input_scale * scale)
        worst = int(row_bounds(q, b).max())
    return q, b, scale


def fitted(
    module: nn.Module, v: Value, where: str, rows: slice = slice(None),
) -> tuple[np.ndarray, np.ndarray | None, float, str]:
    """(weights, bias, weight scale, format) of some rows of a module."""
    kind = _weight_kind(module, where)
    whole, scale = quantize_weight(module.weight.data, kind)
    values = np.asarray(module.weight.data[rows], dtype=np.float64)
    bias = None if module.bias is None else module.bias.data[rows]
    q, b, scale = coarsened(values, bias, v.scale, whole[rows], scale, kind, where)
    return q, b, scale, kind


def weighted(
    g: Lowering, module: nn.Module, v: Value, code: Op, shape: tuple[int, ...], where: str,
    out_scale: float | None, rows: slice = slice(None), params: tuple[int, ...] = (),
) -> Value:
    """LINEAR, CONV2D or DWCONV2D with the weights of a module."""
    if v.dtype != DType.I8 or v.deferred:
        raise ExportError(f"{where}: needs an int8 input, ids go into an Embedding first")
    q, bias, scale, kind = fitted(module, v, where, rows)
    inputs = [v, g.writer.constant(_DTYPES[kind], q, scale)]
    if bias is not None:
        inputs.append(g.writer.constant(DType.I24, bias, v.scale * scale))
    return g.writer.emit(code, inputs, shape, where, out_scale, [v.scale * scale], params=params)


def linear(g: Lowering, module: nn.Linear, v: Value, where: str) -> Value:
    if v.shape[-1] != module.in_features:
        raise ExportError(f"{where}: expects {module.in_features} values per row, gets {v.shape}")
    if id(module) in g.trainable:
        return trainable_linear(g, module, v, where)
    flat = g.rows(v)
    shape = (*flat.shape[:-1], module.out_features)
    out = weighted(g, module, flat, Op.LINEAR, shape, where, g.scale_of(module, "output"))
    return g.reshape(out, (*v.shape[:-1], module.out_features))


def _places(side: int, kernel: int, stride: int, pad: int, where: str) -> int:
    room = side + 2 * pad - kernel
    if room < 0:
        raise ExportError(f"{where}: the window of {kernel} is larger than the picture")
    return room // stride + 1


def _picture(v: Value, where: str) -> tuple[int, int, int]:
    if len(v.shape) != 3 or v.dtype != DType.I8:
        raise ExportError(f"{where}: needs an int8 picture [height, width, channels], gets {v.shape}")
    return v.shape


def conv(g: Lowering, module: nn.Module, v: Value, where: str) -> Value:
    height, width, channels = _picture(v, where)
    depthwise = isinstance(module, nn.DepthwiseConv2d)
    wanted = module.channels if depthwise else module.in_channels
    if channels != wanted:
        raise ExportError(f"{where}: expects {wanted} channels, gets {channels}")
    (kh, kw), stride, pad = module.kernel_size, module.stride, module.padding
    out = channels if depthwise else module.out_channels
    shape = (_places(height, kh, stride, pad, where), _places(width, kw, stride, pad, where), out)
    code = Op.DWCONV2D if depthwise else Op.CONV2D
    return weighted(g, module, v, code, shape, where, g.scale_of(module, "output"), params=(stride, pad))


def pool(g: Lowering, module: nn.Module, v: Value, where: str) -> Value:
    height, width, channels = _picture(v, where)
    size, stride = module.kernel_size, module.stride
    shape = (_places(height, size, stride, 0, where), _places(width, size, stride, 0, where), channels)
    if isinstance(module, nn.MaxPool2d):
        return g.writer.emit(Op.MAXPOOL2D, [v], shape, where, v.scale, params=(size, stride))
    prove(where, size * size * ACTIVATION, "Use a smaller pooling window.")
    return g.writer.emit(Op.AVGPOOL2D, [v], shape, where, g.scale_of(module, "output"),
                         [v.scale / (size * size)], params=(size, stride))


def _table(g: Lowering, module: nn.Module, where: str) -> tuple[int, float, int]:
    """(tensor, scale, largest stored number) of an embedding table."""
    if module.num_embeddings > 256:
        raise ExportError(f"{where}: ids are bytes, so a table has at most 256 rows, not {module.num_embeddings}")
    q, scale = quantize_weight(module.weight.data, _weight_kind(module, where))
    return g.writer.constant(DType.I8, q, scale), scale, int(np.abs(q).max())


def _ids(g: Lowering, v: Value, where: str) -> Value:
    if v.dtype != DType.U8:
        raise ExportError(f"{where}: needs ids (whole numbers) as its input")
    return g.reshape(v, (int(np.prod(v.shape)),))


def embedding(g: Lowering, module: nn.Module, v: Value, where: str) -> Value:
    ids = _ids(g, v, where)
    table, scale, _ = _table(g, module, where)
    shape = (ids.shape[0], module.embedding_dim)
    return g.writer.emit(Op.EMBED, [ids, table], shape, where, scale)


def embedding_sum(g: Lowering, module: nn.Module, v: Value, where: str) -> Value:
    ids = _ids(g, v, where)
    table, scale, largest = _table(g, module, where)
    prove(where, ids.shape[0] * largest, "Sum fewer ids.")
    return g.writer.emit(Op.EMBED_SUM, [ids, table], (module.embedding_dim,), where,
                         g.scale_of(module, "output"), [scale])


def activation(g: Lowering, module: nn.Module, v: Value, where: str) -> Value:
    if isinstance(module, nn.ReLU):
        return g.relu(v, g.scale_of(module, "output"), where)
    if isinstance(module, nn.Tanh):
        return g.tanh(v, where)
    if isinstance(module, nn.Sigmoid):
        return g.sigmoid(v, where)
    if isinstance(module, nn.HardTanh):
        low, high = module.min_val, module.max_val
        return g.apply(lambda x: np.clip(x, low, high), v, g.scale_of(module, "output"), where)
    bend, slope = 0.044715, np.sqrt(2 / np.pi)
    return g.apply(lambda x: 0.5 * x * (1 + np.tanh(slope * (x + bend * x**3))), v,
                   g.scale_of(module, "output"), where)


def flatten(g: Lowering, module: nn.Module, v: Value, where: str) -> Value:
    return g.reshape(v, (int(np.prod(v.shape)),))


def dropout(g: Lowering, module: nn.Module, v: Value, where: str) -> Value:
    return v


