"""The TI-84 Plus CE, emulated: builds the runtime for the eZ80 and runs a model on it.

    from waggle.targets import ti84ce
    if ti84ce.available():
        result = ti84ce.run(program.to_bytes(), [input_bytes])
        result.outputs, result.error, result.cycles

On-device learning (DESIGN.md, sections 11 and 13) runs there too:

        learned = ti84ce.learn(program.to_bytes(), [(input_bytes, target), ...])
        learned.block, [step.learn_cycles for step in learned.steps]
        guarded = ti84ce.learn_guarded(program.to_bytes(), [(batch_pairs, kept_pairs), ...])
        [(call.accepted, call.block) for call in guarded.calls]

The model's memory, the learn memory and, for guarded learning, a second learn memory's worth of spare share the
harness's 153,600 bytes of LCD RAM; what comes back (the learn memory, and ten bytes per step) shares 57,304
bytes of results.

The processor is emulated cycle by cycle (cemu-headless, revision M hardware) with a stub boot ROM that has no TI
code. The screen's memory traffic is not modelled, so every time is a floor. Set WAGGLE_CEDEV and WAGGLE_CEMU.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..export.checks import FormatError
from ..export.fileformat import from_bytes
from ._ti84ce_build import KERNELS, Build, TargetError, build, missing
from ._ti84ce_jobs import BAD_JOB, OPEN_ONLY, OUTPUTS, PROFILE, TOO_BIG, TRACE, Answer, Call, Job, execute
from ._ti84ce_learn import GUARD, LEARN, Guarded, Pair, Step, guard_job, learn_job

__all__ = ["KERNELS", "Result", "TargetError", "available", "build", "missing", "run", "Job", "Call", "Answer", "execute",
           "TRACE", "OUTPUTS", "PROFILE", "OPEN_ONLY", "TOO_BIG", "BAD_JOB",
           "LEARN", "GUARD", "learn", "learn_guarded", "learn_job", "guard_job", "LearnResult", "GuardResult",
           "Step", "Guarded"]


@dataclass(frozen=True)
class Result:
    outputs: list[bytes]     # of the last run; empty if the model was refused or a run failed
    error: int               # 0, or a WGL_E_ reason of runtime/waggle.h
    cycles: int              # processor cycles of one wgl_run (mean over `repeat`), timer overhead taken off
    code_bytes: int          # the runtime's code and constants on the eZ80


def available() -> bool:
    return not missing()


def _io_counts(model: bytes, inputs: list[bytes]) -> int:
    """How many outputs the model has; checks the inputs as the host runtime does. 0 for a file Python refuses."""
    try:
        program = from_bytes(model)
    except FormatError:
        return 0
    if len(inputs) != len(program.inputs):
        raise ValueError(f"the model takes {len(program.inputs)} inputs, got {len(inputs)}")
    for index, data in zip(program.inputs, inputs):
        if len(data) != program.tensors[index].nbytes:
            raise ValueError(f"an input takes {program.tensors[index].nbytes} bytes, got {len(data)}")
    return len(program.outputs)


def run(model: bytes, inputs: list[bytes], repeat: int = 1, kernels: str = "asm") -> Result:
    """Opens the model, then runs it `repeat` times with these inputs (state carries over between runs).

    kernels chooses the inner loops: "asm" (runtime/ez80) or "c" (runtime/kernels.c), same bytes either way.

    Raises TargetError if the emulated program does not finish, or the model needs more memory than the
    harness has (153,600 bytes). Then there is no number at all.
    """
    if not 1 <= repeat <= 0xFFFF:
        raise ValueError("repeat has to be 1 to 65535")
    built = build(kernels)
    job = Job(model, (b"".join(inputs),), OUTPUTS, repeat, n_outputs=_io_counts(model, list(inputs)))
    (answer,), _ = execute(built, [job])
    if answer.reason in (TOO_BIG, BAD_JOB):
        raise TargetError("the model needs more memory than the harness has" if answer.reason == TOO_BIG
                          else "the inputs do not fit the model")
    if answer.reason:
        return Result([], answer.reason, 0, built.code_bytes)
    call = answer.calls[0]
    outputs = [] if call.error else call.outputs
    return Result(outputs, call.error, round(call.cycles / repeat), built.code_bytes)


@dataclass(frozen=True)
class LearnResult:
    error: int               # 0, or why the model was refused or wgl_learn_start failed
    steps: list[Step]        # one per example: the reasons of wgl_run and wgl_learn, and their cycles
    block: bytes             # the learn memory afterwards
    code_bytes: int


@dataclass(frozen=True)
class GuardResult:
    error: int               # 0, or why the model was refused or wgl_learn_start failed
    calls: list[Guarded]     # one per guarded call: reason, accepted, cycles, the learn memory afterwards
    code_bytes: int


# Emulated time a learning job may take: a step of a few thousand weights is about a second of the calculator's.
LEARNING_LIMIT_MS = 3_600_000


def _learning(job: Job, kernels: str, limit_ms: int) -> tuple[Answer, Build]:
    built = build(kernels)
    (answer,), _ = execute(built, [job], limit_ms)
    if answer.reason in (TOO_BIG, BAD_JOB):
        raise TargetError("the model and its learn memory need more than the harness has" if answer.reason == TOO_BIG
                          else "the examples do not fit the model")
    return answer, built


def learn(model: bytes, examples: list[Pair], kernels: str = "asm",
          limit_ms: int = LEARNING_LIMIT_MS) -> LearnResult:
    """wgl_learn_start, then wgl_run and wgl_learn(target) for every (input bytes, target) pair.

    The input bytes are all inputs of the model, joined. A step that fails is recorded and the next one is taken.
    """
    answer, built = _learning(learn_job(model, examples), kernels, limit_ms)
    return LearnResult(answer.reason or answer.start, answer.steps, answer.block, built.code_bytes)


def learn_guarded(model: bytes, calls: list[tuple[list[Pair], list[Pair]]], kernels: str = "asm",
                  limit_ms: int = LEARNING_LIMIT_MS) -> GuardResult:
    """wgl_learn_start, then one wgl_learn_guarded for every (batch, kept) of (input bytes, target) pairs."""
    answer, built = _learning(guard_job(model, calls), kernels, limit_ms)
    return GuardResult(answer.reason or answer.start, answer.guards, built.code_bytes)
