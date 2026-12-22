"""The harness's jobs that learn (wgl_learn and wgl_learn_guarded on the eZ80), and what they leave behind.

The format is described in targets/ti84ce/harness/main.c: such a job has one "call" that holds all the examples,
each the bytes of the inputs followed by the target byte.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

from ..export.checks import FormatError
from ..export.fileformat import from_bytes

LEARN, GUARD = 16, 32
_OUTPUTS, _TRACE = 2, 1        # as in _ti84ce_jobs, which imports this module
Pair = tuple[bytes, int]       # the joined input bytes and the target class


@dataclass(frozen=True)
class Step:
    run_error: int             # the reason of wgl_run
    learn_error: int           # the reason of wgl_learn
    run_cycles: int
    learn_cycles: int
    outputs: tuple[bytes, ...] = ()     # if asked for
    block: bytes = b""                  # if traced: the learn memory after this step


@dataclass(frozen=True)
class Guarded:
    error: int                 # the reason of wgl_learn_guarded
    accepted: bool
    cycles: int
    block: bytes               # the learn memory after the call


def _sizes(model: bytes) -> tuple[int | None, int]:
    """The bytes of all inputs together and the number of outputs; (None, 0) for a file Python refuses."""
    try:
        program = from_bytes(model)
    except FormatError:
        return None, 0
    return sum(program.tensors[i].nbytes for i in program.inputs), len(program.outputs)


def _examples(pairs: list[Pair], size: int | None) -> bytes:
    found = []
    for data, target in pairs:
        if size is not None and len(data) != size:
            raise ValueError(f"the inputs of an example take {size} bytes, got {len(data)}")
        if not 0 <= target <= 255:
            raise ValueError(f"a target is one byte, got {target}")
        found.append(bytes(data) + bytes([target]))
    return b"".join(found)


def learn_job(model: bytes, examples: list[Pair], outputs: bool = False, trace: bool = False):
    """A Job: wgl_learn_start, then wgl_run and wgl_learn for every example.

    outputs: also keep the model's outputs of every run. trace: also keep the learn memory after every step.
    """
    from ._ti84ce_jobs import Job

    size, n_outputs = _sizes(model)
    flags = LEARN | (_OUTPUTS if outputs else 0) | (_TRACE if trace else 0)
    return Job(model, (_examples(examples, size),), flags, n_outputs=n_outputs, examples=len(examples))


def guard_job(model: bytes, calls: list[tuple[list[Pair], list[Pair]]]):
    """A Job: wgl_learn_start, then one wgl_learn_guarded for every (batch, kept)."""
    from ._ti84ce_jobs import Job

    size, _ = _sizes(model)
    parts = []
    for batch, kept in calls:
        if max(len(batch), len(kept)) > 0xFFFF:
            raise ValueError("a batch and a kept set have at most 65535 examples")
        parts.append(struct.pack("<HH", len(batch), len(kept)) + _examples(batch, size) + _examples(kept, size))
    return Job(model, (b"".join(parts),), GUARD, examples=len(calls))


def _block(r) -> bytes:
    return r.take(r.number(4))


def _step(r, job) -> Step:
    run_error, learn_error, run_cycles, learn_cycles = r.number(1), r.number(1), r.number(4), r.number(4)
    outputs = tuple(_block(r) for _ in range(job.n_outputs)) if job.flags & _OUTPUTS else ()
    block = _block(r) if job.flags & _TRACE else b""
    return Step(run_error, learn_error, run_cycles, learn_cycles, outputs, block)


def _guarded(r) -> Guarded:
    error, accepted, cycles = r.number(1), r.number(1), r.number(4)
    return Guarded(error, bool(accepted), cycles, _block(r))


def read_learning(r, job) -> tuple[int, list[Step], list[Guarded], bytes]:
    """What a LEARN or GUARD job left after its open reason: start, steps, guarded calls, final learn memory."""
    start = r.number(1)
    if start:
        return start, [], [], b""
    if job.flags & GUARD:
        return start, [], [_guarded(r) for _ in range(job.examples)], b""
    steps = [_step(r, job) for _ in range(job.examples)]
    return start, steps, [], _block(r)
