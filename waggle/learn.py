"""The Python twin of one learning step: the same numbers as runtime/learn.c (DESIGN.md, section 11)."""
from __future__ import annotations

import struct
from collections.abc import Callable

import numpy as np

from .export.checks import SUM_LIMIT, FormatError, Reason, row_bounds, weight_values
from .export.graph import RELU, DType, LearnRecord, Program, pack, unpack
from .export.learnblock import BIAS_LIMIT, HEAD, MASTER_LIMIT, Layer, layout, read_rows


def round_shift(a: np.ndarray, shift: int) -> np.ndarray:
    """(a + half) >> shift; `>>` rounds down, also for negative numbers."""
    return (a + (1 << (shift - 1))) >> shift


def gradient(logits: np.ndarray, table: np.ndarray, target: int) -> np.ndarray:
    """Softmax of the logits minus the target, in 127ths."""
    u = table[np.minimum(255, logits.max() - logits)]
    total = int(u.sum())
    g = (u * 127 + total // 2) // total
    g[target] -= 127
    return g


def _gradients(program: Program, block: bytearray, read: Callable[[int], np.ndarray], target: int) -> list:
    """G of every record, the last one computed first, with the weights from before this step."""
    layers, records = layout(program), program.learn
    logits = read(program.ops[layers[-1].op].output).astype(np.int64)
    g = [gradient(logits, weight_values(program, records[-1].table), target)]
    for k in range(len(layers) - 1, 0, -1):
        weights = read_rows(bytes(block), layers[k])[0]
        r, before = records[k], program.ops[layers[k - 1].op]
        down = np.clip(round_shift((weights.T @ g[0]) * r.back_mult, r.back_shift), -127, 127)
        if before.flags & RELU:
            down = np.where(read(before.output) == 0, 0, down)
        g.insert(0, down)
    return g


def _update(block: bytearray, layer: Layer, r: LearnRecord, x: np.ndarray, g: np.ndarray) -> int:
    """All rows of one record. Returns how many were left as they were."""
    w, m, b = read_rows(bytes(block), layer)
    new_m = np.clip(m - round_shift(np.outer(g, x) * r.w_mult, r.w_shift), -MASTER_LIMIT, MASTER_LIMIT)
    new_w = (new_m + 128) >> 8
    new_b = np.clip(b - round_shift(g * r.b_mult, r.b_shift), -BIAS_LIMIT, BIAS_LIMIT)
    fits = row_bounds(new_w, new_b) <= SUM_LIMIT
    count = layer.out * layer.n
    block[layer.w_at:layer.w_at + count] = pack(np.where(fits[:, None], new_w, w), DType.I8)
    block[layer.m_at:layer.m_at + 2 * count] = pack(np.where(fits[:, None], new_m, m), DType.I16)
    block[layer.b_at:layer.b_at + 3 * layer.out] = pack(np.where(fits, new_b, b), DType.I24)
    return int((~fits).sum())


def step(program: Program, block: bytearray, read: Callable[[int], np.ndarray], target: int) -> None:
    """One learning step on `block`, after a run. `read(i)` gives the numbers of tensor i."""
    layers = layout(program)
    if not 0 <= target < layers[-1].out:
        raise FormatError(Reason.ID, f"target {target} is not one of the {layers[-1].out} classes")
    gradients = _gradients(program, block, read, target)
    skipped = 0
    for layer, r, g in zip(layers, program.learn, gradients):
        block[layer.g_at:layer.g_at + layer.out] = pack(g, DType.I8)
    for layer, r, g in zip(layers, program.learn, gradients):
        skipped += _update(block, layer, r, read(program.ops[layer.op].inputs[0]).astype(np.int64), g)
    steps, before = struct.unpack_from("<II", block)
    block[:HEAD] = struct.pack("<II", (steps + 1) & 0xFFFFFFFF, (before + skipped) & 0xFFFFFFFF)


def learned_inputs(program: Program, block: bytearray, index: int) -> dict[int, np.ndarray]:
    """For operation `index`, what is read from the block in place of the file: {input position: numbers}."""
    for layer in layout(program):
        if layer.op == index:
            weights = unpack(bytes(block[layer.w_at:layer.w_at + layer.out * layer.n]), DType.I8, (layer.out, layer.n))
            bias = unpack(bytes(block[layer.b_at:layer.b_at + 3 * layer.out]), DType.I24, (layer.out,))
            return {1: weights, 2: bias}
    return {}
