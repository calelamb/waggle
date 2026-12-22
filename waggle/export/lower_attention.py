"""SelfAttention: per head three LINEAR, MATMUL, SOFTMAX and WSUM; the heads are joined by CONCAT."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from waggle import nn

from .graph import CAUSAL, DType, Op
from .lower_builder import Value
from .lower_layers import linear, weighted
from .lower_scale import ExportError, prove

if TYPE_CHECKING:
    from .lower_trace import Lowering


def _head(g: Lowering, module: nn.SelfAttention, v: Value, head: int, where: str) -> Value:
    time, size = v.shape[0], module.dim // module.heads
    rows = slice(head * size, (head + 1) * size)
    query, key, value = (
        weighted(g, layer, v, Op.LINEAR, (time, size), f"{where}.{name}", g.scale_of(layer, "output"), rows)
        for name, layer in (("query", module.query), ("key", module.key), ("value", module.value))
    )
    prove(f"{where} (scores)", size * query.bound * key.bound, "Use more heads or a smaller dim.")
    score_scale = g.scale_of(module, "scores")
    scores = g.writer.emit(Op.MATMUL, [query, key], (time, time), f"{where} (scores)", score_scale,
                           [query.scale * key.scale / np.sqrt(size)])
    table = np.rint(255 * np.exp(-np.arange(256) * scores.scale)).astype(np.int64)
    exponential = g.writer.constant(DType.U8, table)
    # Each row of the result adds up to 127 and at most half a step for every place.
    attention = g.writer.emit(Op.SOFTMAX, [scores, exponential], (time, time), f"{where} (softmax)", 1 / 127,
                              flags=CAUSAL if module.causal else 0, row_sum=127 + time)
    prove(f"{where} (mix)", attention.row_sum * value.bound, "Use a shorter sequence.")
    out_scale = g.scale_of(module, "output" if module.out is None else "mixed")
    return g.writer.emit(Op.WSUM, [attention, value], (time, size), f"{where} (mix)", out_scale,
                         [attention.scale * value.scale])


def self_attention(g: Lowering, module: nn.SelfAttention, v: Value, where: str) -> Value:
    if len(v.shape) != 2 or v.shape[1] != module.dim or v.dtype != DType.I8 or v.deferred:
        raise ExportError(f"{where}: needs int8 values [time, {module.dim}], gets {v.shape}")
    heads = [_head(g, module, v, h, where) for h in range(module.heads)]
    mixed = heads[0] if len(heads) == 1 else g.concat(heads, heads[0].scale, f"{where} (heads)")
    if module.out is None:
        return mixed
    return linear(g, module.out, mixed, f"{where}.out")
