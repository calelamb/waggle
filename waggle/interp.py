"""The integer interpreter: the reference for the C runtime.

It uses the same memory layout as the runtime (one arena and one state, tensors at their offsets), so
shared places and leftovers from the run before behave exactly as on the calculator.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from . import learn as learning
from .export.checks import SUM_LIMIT, FormatError, Reason, validate
from .export.graph import CAUSAL, LIMITS, RELU, WIDE, DType, Kind, Op, Operation, Program, pack, unpack
from .export.learnblock import check_block, fresh_block

NUMPY_TYPES = {DType.I8: np.int8, DType.I16: np.int16, DType.I24: np.int32, DType.U8: np.uint8,
               DType.I4: np.int8, DType.T2: np.int8}


def round_shift(a: np.ndarray, op: Operation) -> np.ndarray:
    """(a + half) >> shift, then clamped. `>>` rounds down, also for negative numbers."""
    low, high = (-32767, 32767) if op.flags & WIDE else (0 if op.flags & RELU else -127, 127)
    return np.clip((np.asarray(a, dtype=np.int64) + (1 << (op.shift - 1))) >> op.shift, low, high)


def requant(a: np.ndarray, op: Operation) -> np.ndarray:
    """From a sum back to 8 (or 16) bits. No accepted program reaches the clip (DESIGN.md, section 10)."""
    return round_shift(np.clip(a, -SUM_LIMIT, SUM_LIMIT) * op.mult, op)


def _bias(x: list[np.ndarray]) -> np.ndarray | int:
    return x[2] if len(x) > 2 else 0


def _linear(op: Operation, x: list[np.ndarray]) -> np.ndarray:
    return requant(x[0] @ x[1].T + _bias(x), op)


def _embed(op: Operation, x: list[np.ndarray]) -> np.ndarray:
    ids, table = x
    if ids.max() >= len(table):
        raise ValueError(f"id {ids.max()} is outside of a table with {len(table)} rows")
    rows = table[ids]
    return rows if op.code == Op.EMBED else requant(rows.sum(axis=0), op)


def _lut(op: Operation, x: list[np.ndarray]) -> np.ndarray:
    return x[1][x[0] + 128]


def _add(op: Operation, x: list[np.ndarray]) -> np.ndarray:
    return round_shift(x[0] * op.mult + x[1] * op.params[0], op)


def _mul(op: Operation, x: list[np.ndarray]) -> np.ndarray:
    return requant(x[0] * x[1], op)


def _concat(op: Operation, x: list[np.ndarray]) -> np.ndarray:
    return np.concatenate(x, axis=-1)


def _conv(op: Operation, x: list[np.ndarray]) -> np.ndarray:
    a, w = x[0], x[1]
    stride, pad = op.params[0], op.params[1]
    kh, kw = w.shape[1], w.shape[2]
    padded = np.pad(a, ((pad, pad), (pad, pad), (0, 0)))
    rows = (padded.shape[0] - kh) // stride + 1
    columns = (padded.shape[1] - kw) // stride + 1
    sums = np.zeros((rows, columns, w.shape[0]), dtype=np.int64)
    for i in range(rows):
        for j in range(columns):
            window = padded[i * stride:i * stride + kh, j * stride:j * stride + kw]
            if op.code == Op.CONV2D:
                sums[i, j] = w.reshape(len(w), -1) @ window.ravel()
            else:
                sums[i, j] = np.einsum("ckl,klc->c", w, window)
    return requant(sums + _bias(x), op)


def _pool(op: Operation, x: list[np.ndarray]) -> np.ndarray:
    a = x[0]
    size, stride = op.params[0], op.params[1]
    rows = (a.shape[0] - size) // stride + 1
    columns = (a.shape[1] - size) // stride + 1
    out = np.zeros((rows, columns, a.shape[2]), dtype=np.int64)
    for i in range(rows):
        for j in range(columns):
            window = a[i * stride:i * stride + size, j * stride:j * stride + size]
            out[i, j] = window.max(axis=(0, 1)) if op.code == Op.MAXPOOL2D else window.sum(axis=(0, 1))
    return out if op.code == Op.MAXPOOL2D else requant(out, op)


def _matmul(op: Operation, x: list[np.ndarray]) -> np.ndarray:
    return requant(x[0] @ x[1].T, op)


def _softmax(op: Operation, x: list[np.ndarray]) -> np.ndarray:
    rows = np.atleast_2d(x[0])
    out = np.zeros_like(rows)
    for i, row in enumerate(rows):
        counted = row[:i + 1] if op.flags & CAUSAL else row
        u = x[1][np.minimum(255, counted.max() - counted)]
        total = int(u.sum())
        if total:
            out[i, :len(counted)] = (u * 127 + total // 2) // total
    return out


def _wsum(op: Operation, x: list[np.ndarray]) -> np.ndarray:
    return requant(x[0] @ x[1], op)


def _argmax(op: Operation, x: list[np.ndarray]) -> np.ndarray:
    return np.atleast_2d(x[0]).argmax(axis=1)


def _requant(op: Operation, x: list[np.ndarray]) -> np.ndarray:
    return requant(x[0], op)


# COPY is not here: it moves bytes and never looks at the numbers.
KERNELS: dict[Op, Callable[[Operation, list[np.ndarray]], np.ndarray]] = {
    Op.LINEAR: _linear, Op.EMBED: _embed, Op.EMBED_SUM: _embed, Op.LUT: _lut, Op.ADD: _add, Op.MUL: _mul,
    Op.CONCAT: _concat, Op.CONV2D: _conv, Op.DWCONV2D: _conv, Op.MAXPOOL2D: _pool, Op.AVGPOOL2D: _pool,
    Op.MATMUL: _matmul, Op.SOFTMAX: _softmax, Op.WSUM: _wsum, Op.ARGMAX: _argmax, Op.REQUANT: _requant,
}


def quantize_input(value: object, dtype: DType, scale: float) -> np.ndarray:
    """The stored numbers for one input. Fractions are divided by the scale; whole-number arrays are taken as is."""
    if hasattr(value, "numpy"):
        value = value.numpy()
    array = np.asarray(value)
    low, high = LIMITS[dtype]
    if array.dtype.kind == "f":
        if not np.all(np.isfinite(array)):
            raise ValueError("an input contains NaN or infinity")
        if dtype == DType.U8:
            if not np.array_equal(array, np.rint(array)):
                raise ValueError("tokens have to be whole numbers")
        else:
            if not scale > 0:
                raise ValueError(f"the input has no usable scale ({scale})")
            array = np.clip(np.rint(array / scale), max(low, -high), high)
    if array.size and (array.min() < low or array.max() > high):
        raise ValueError(f"input values outside of {dtype.name} ({low} to {high})")
    return array.astype(np.int64)


class Interpreter:
    """Runs a program and keeps its state between calls."""

    def __init__(self, program: Program) -> None:
        self.program = validate(program)
        self._memory = {Kind.ARENA: bytearray(program.arena_size), Kind.STATE: bytearray(program.state_size),
                        Kind.WEIGHTS: program.weights}
        self._block: bytearray | None = None    # the learn memory while learning is attached
        self._ran = False                       # a run has finished and nothing was learned from it yet

    def reset(self) -> None:
        """Clears the state (and the arena), like wgl_start."""
        self._memory[Kind.ARENA][:] = bytes(self.program.arena_size)
        self._memory[Kind.STATE][:] = bytes(self.program.state_size)
        self._ran = False

    # ---- learning (DESIGN.md, section 11) ----

    def _attach(self, block: bytearray | None) -> None:
        self._block, self._ran = block, False

    def learn_start(self) -> None:
        """A fresh learn memory with the weights of the program; from now on the twin uses it."""
        self._attach(None)
        if not self.program.learn:
            raise FormatError(Reason.LEARN, "this program has nothing to learn")
        self._attach(bytearray(fresh_block(self.program)))

    def learn_resume(self, block: bytes) -> None:
        """Goes on with a saved block, after the same checks as wgl_learn_resume."""
        self._attach(None)
        block = bytes(block)
        check_block(self.program, block)
        self._attach(bytearray(block))

    def learn(self, target: int) -> None:
        """One learning step towards class `target`, after a run."""
        if self._block is None or not self._ran:
            raise FormatError(Reason.LEARN, "call learn_start or learn_resume, then run, then learn")
        learning.step(self.program, self._block, self.read, int(target))
        self._ran = False

    def learn_block(self) -> bytes:
        """The bytes of the learn memory, as the C runtime holds them."""
        if self._block is None:
            raise FormatError(Reason.LEARN, "learning is not attached")
        return bytes(self._block)

    @property
    def steps(self) -> int:
        return int.from_bytes(self.learn_block()[0:4], "little")

    @property
    def skipped(self) -> int:
        """Rows left as they were, because the new row would have broken section 10."""
        return int.from_bytes(self.learn_block()[4:8], "little")

    @property
    def receipt(self) -> int:
        """A CRC of everything that was learned from (DESIGN.md, section 13)."""
        return int.from_bytes(self.learn_block()[8:12], "little")

    # ---- guarded learning (DESIGN.md, section 13) ----

    def _examples(self, inputs: object, targets: object) -> list[tuple[np.ndarray, int]]:
        """(stored numbers of the input, target) of every example, all checked before anything runs.
        An input is taken as `run` takes it: fractions are divided by the scale, whole numbers are stored ones."""
        t = self.program.tensors[self.program.inputs[0]]
        inputs, targets = list(inputs), list(targets)
        if len(inputs) != len(targets) or len(targets) > 0xFFFF:
            raise ValueError(f"need a target for every input, at most 65535; got {len(inputs)} and {len(targets)}")
        found = []
        for value, target in zip(inputs, targets):
            numbers = quantize_input(value, t.dtype, t.scale)
            if numbers.size != t.count:
                raise ValueError(f"an input needs the shape {t.shape}, got {numbers.shape}")
            if int(target) != target or not 0 <= int(target) <= 255:
                raise ValueError(f"a target is a byte, got {target}")
            found.append((numbers.reshape(t.shape), int(target)))
        return found

    def _score(self, examples: list[tuple[np.ndarray, int]]) -> int:
        """How many of them the model gets right, from a cleared memory."""
        self.reset()
        logits = self.program.ops[self.program.learn[-1].op].output
        right = 0
        for x, target in examples:
            self.run(x)
            right += int(self.read(logits).argmax()) == target
        return right

    def _study(self, examples: list[tuple[np.ndarray, int]]) -> None:
        self.reset()
        for x, target in examples:
            self.run(x)
            self.learn(target)

    def learn_guarded(self, batch_inputs: object, batch_targets: object,
                      kept_inputs: object, kept_targets: object) -> bool:
        """Learns from the batch and keeps it only if at least as many kept examples are right as before,
        like wgl_learn_guarded. If anything fails, the learn memory is as it was and the error is raised."""
        if len(self.program.inputs) != 1:
            raise FormatError(Reason.IO, "guarded learning is for models with one input")
        if self._block is None:
            raise FormatError(Reason.LEARN, "call learn_start or learn_resume first")
        batch = self._examples(batch_inputs, batch_targets)
        kept = self._examples(kept_inputs, kept_targets)
        before = self._score(kept)
        saved, accepted = bytes(self._block), False
        try:
            self._study(batch)
            accepted = self._score(kept) >= before
        finally:
            if not accepted:
                self._block[:] = saved
            self._ran = False
        return accepted

    def tensor_bytes(self, index: int) -> bytes:
        t = self.program.tensors[index]
        return bytes(self._memory[t.kind][t.offset:t.offset + t.nbytes])

    def read(self, index: int) -> np.ndarray:
        """The stored numbers of a tensor, as a new array."""
        t = self.program.tensors[index]
        return unpack(self.tensor_bytes(index), t.dtype, t.shape).astype(NUMPY_TYPES[t.dtype])

    def _write(self, index: int, data: bytes) -> None:
        t = self.program.tensors[index]
        self._memory[t.kind][t.offset:t.offset + t.nbytes] = data

    def _execute(self, step: int, op: Operation) -> None:
        if op.code == Op.COPY:
            self._write(op.output, self.tensor_bytes(op.inputs[0]))
            return
        tensors = self.program.tensors
        x = [unpack(self.tensor_bytes(i), tensors[i].dtype, tensors[i].shape) for i in op.inputs]
        out = tensors[op.output]
        if self._block is not None:
            for position, values in learning.learned_inputs(self.program, self._block, step).items():
                x[position] = values
        self._write(op.output, pack(KERNELS[op.code](op, x).reshape(out.shape), out.dtype))

    def run(self, *inputs: object, trace: Callable[[int, bytes], None] | None = None):
        """One example. Returns the output as an integer array, or a tuple if there are several.

        `trace(step, bytes)` is called after every operation with the bytes of its output.
        """
        program = self.program
        if len(inputs) != len(program.inputs):
            raise ValueError(f"the program takes {len(program.inputs)} inputs, got {len(inputs)}")
        for index, value in zip(program.inputs, inputs):
            t = program.tensors[index]
            numbers = quantize_input(value, t.dtype, t.scale)
            if numbers.size != t.count:
                raise ValueError(f"an input needs the shape {t.shape}, got {numbers.shape}")
            self._write(index, pack(numbers.reshape(t.shape), t.dtype))
        self._ran = False
        for step, op in enumerate(program.ops):
            self._execute(step, op)
            if trace is not None:
                trace(step, self.tensor_bytes(op.output))
        self._ran = True
        results = tuple(self.read(i) for i in program.outputs)
        return results[0] if len(results) == 1 else results

    __call__ = run


def run(program: Program, *inputs: object, trace: Callable[[int, bytes], None] | None = None):
    """Runs the program once, with an empty state."""
    return Interpreter(program).run(*inputs, trace=trace)
