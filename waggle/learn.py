"""The Python twin of one learning step: the same numbers as runtime/learn.c (DESIGN.md, section 11), and the
check of what a device says it learned (section 13).

    log = wg.learn.Log()                        # add(x, target) for every example the device learns from
    verdict = wg.learn.verify(program, block, log.inputs, log.targets)
"""
from __future__ import annotations

import struct
import zlib
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .export.checks import SUM_LIMIT, FormatError, Reason, row_bounds, weight_values
from .export.graph import RELU, DType, LearnRecord, Program, pack, unpack
from .export.learnblock import BIAS_LIMIT, HEAD, MASTER_LIMIT, Layer, check_block, layout, read_rows


def round_shift(a: np.ndarray, shift: int) -> np.ndarray:
    """(a + half) >> shift; `>>` rounds down, also for negative numbers."""
    return (a + (1 << (shift - 1))) >> shift


def _message_tail(x: bytes, target: int) -> bytes:
    """What one step depended on: the input of the first record and the target."""
    return x + bytes((target,))


def next_receipt(receipt: int, tail: bytes) -> int:
    """CRC-32(receipt, low byte first || x || target), as wgl_learn makes it."""
    return zlib.crc32(tail, zlib.crc32(struct.pack("<I", receipt)))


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
    steps, before, receipt = struct.unpack_from("<III", block)
    seen = _message_tail(pack(read(program.ops[layers[0].op].inputs[0]), DType.I8), target)
    block[:HEAD] = struct.pack("<III", (steps + 1) & 0xFFFFFFFF, (before + skipped) & 0xFFFFFFFF,
                               next_receipt(receipt, seen))


def learned_inputs(program: Program, block: bytearray, index: int) -> dict[int, np.ndarray]:
    """For operation `index`, what is read from the block in place of the file: {input position: numbers}."""
    for layer in layout(program):
        if layer.op == index:
            weights = unpack(bytes(block[layer.w_at:layer.w_at + layer.out * layer.n]), DType.I8, (layer.out, layer.n))
            bias = unpack(bytes(block[layer.b_at:layer.b_at + 3 * layer.out]), DType.I24, (layer.out,))
            return {1: weights, 2: bias}
    return {}


# ---- checking what a device says it learned (DESIGN.md, section 13) ----

_CRC_TABLE = tuple(zlib.crc32(bytes((n,)), 0xFFFFFFFF) ^ 0xFFFFFFFF for n in range(256))
_BY_TOP_BYTE = {entry >> 24: n for n, entry in enumerate(_CRC_TABLE)}


def previous_receipt(receipt: int, tail: bytes) -> int:
    """The receipt before a step, from the one after it: CRC-32 can be run backwards over known bytes."""
    register = receipt ^ 0xFFFFFFFF
    for byte in reversed(bytes(4) + tail):     # the four bytes of the old receipt come out last
        index = _BY_TOP_BYTE[register >> 24]
        register = (((register ^ _CRC_TABLE[index]) << 8) & 0xFFFFFFFF) | (index ^ byte)
    return register ^ 0xFFFFFFFF


def _one_byte_changes(length: int) -> set[int]:
    """How the CRC of a message can differ when one byte after the old receipt differs."""
    zeros = bytes(4 + length)
    base, found = zlib.crc32(zeros), set()
    for at in range(4, len(zeros)):
        head, rest = zlib.crc32(zeros[:at]), zeros[at + 1:]
        found.update(zlib.crc32(rest, zlib.crc32(bytes((v,)), head)) ^ base for v in range(1, 256))
    return found


@dataclass(frozen=True)
class Verdict:
    """What `verify` found. `steps` is how many examples of the log were replayed. `first_difference` is the
    index (from 0) of the first example where the log and the device parted, or None if that can't be told."""

    same: bool
    steps: int
    first_difference: int | None = None


def _parted(steps: int, receipt: int, receipts: Sequence[int], tails: Sequence[bytes]) -> int | None:
    """Where the log parted from a block that took `steps` steps and has `receipt`. receipts[i] is the
    log's receipt after i examples, tails[i] the bytes of example i.

    With as many examples as steps, the block's receipt is run backwards through the log: behind a single
    wrong example these are the device's true receipts, in front of it the log's own are. The wrong example
    is the one where the two differ by exactly one byte of it. This is a deduction from 32 bits: it names
    a changed target or one changed byte of x; otherwise it says None (and, rarely, names a wrong place).
    """
    if steps != len(tails):
        return steps if steps < len(tails) and receipts[steps] == receipt else None
    if not tails or receipts[-1] == receipt:    # the log fits, so the block itself was changed
        return None
    changes, found, wanted = _one_byte_changes(len(tails[0])), [], receipt
    for i in reversed(range(len(tails))):
        if receipts[i + 1] ^ wanted in changes:
            found.append(i)
        wanted = previous_receipt(wanted, tails[i])
    return found[0] if len(found) == 1 else None


def verify(program: Program, block: bytes, inputs: Iterable, targets: Iterable) -> Verdict:
    """Replays learning from wgl_learn_start over the examples and compares with `block`, byte for byte.

    Raises FormatError if the block is not one of this program, or an example can't be run or learned.
    A model with state is replayed as one sequence from a cleared state.
    """
    from .interp import Interpreter            # the interpreter imports this module

    block, inputs, targets = bytes(block), list(inputs), [int(t) for t in targets]
    if len(inputs) != len(targets):
        raise ValueError(f"the log has {len(inputs)} inputs and {len(targets)} targets")
    check_block(program, block)
    twin = Interpreter(program)
    twin.learn_start()
    receipts, tails = [0], []
    first = program.ops[layout(program)[0].op].inputs[0]
    for x, target in zip(inputs, targets):
        twin.run(x)
        twin.learn(target)
        tails.append(_message_tail(twin.tensor_bytes(first), target))
        receipts.append(twin.receipt)
    if twin.learn_block() == block:
        return Verdict(True, len(tails))
    steps, _, receipt = struct.unpack_from("<III", block)
    return Verdict(False, len(tails), _parted(steps, receipt, receipts, tails))


class Log:
    """The examples a device learned from, in order. Saved as an .npz with the arrays `inputs` and `targets`."""

    def __init__(self, inputs: Iterable = (), targets: Iterable = ()) -> None:
        self.inputs = [np.array(x) for x in inputs]
        self.targets = [int(t) for t in targets]
        if len(self.inputs) != len(self.targets):
            raise ValueError(f"a log needs a target for every input, got {len(self.inputs)} and {len(self.targets)}")

    def add(self, x: object, target: int) -> None:
        self.inputs.append(np.array(x.numpy() if hasattr(x, "numpy") else x))
        self.targets.append(int(target))

    def save(self, path: str | Path) -> None:
        if not self.inputs:
            raise ValueError("the log is empty")
        np.savez(path, inputs=np.stack(self.inputs), targets=np.array(self.targets))

    @classmethod
    def load(cls, path: str | Path) -> "Log":
        """Raises OSError or ValueError if the file is not such a log."""
        with np.load(path, allow_pickle=False) as found:
            if not isinstance(found, np.lib.npyio.NpzFile) or {"inputs", "targets"} - set(found.files):
                raise ValueError(f"{path} needs the arrays 'inputs' and 'targets'")
            return cls(found["inputs"], found["targets"])
