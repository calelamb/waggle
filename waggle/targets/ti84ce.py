"""The TI-84 Plus CE, emulated: builds the runtime for the eZ80 and runs a model on it.

    from waggle.targets import ti84ce
    if ti84ce.available():
        result = ti84ce.run(program.to_bytes(), [input_bytes])
        result.outputs, result.error, result.cycles

The processor is emulated cycle by cycle (cemu-headless, revision M hardware) with a stub boot ROM that has no TI
code. The screen's memory traffic is not modelled, so every time is a floor. Set WAGGLE_CEDEV and WAGGLE_CEMU.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..export.checks import FormatError
from ..export.fileformat import from_bytes
from ._ti84ce_build import KERNELS, Build, TargetError, build, missing
from ._ti84ce_jobs import BAD_JOB, OPEN_ONLY, OUTPUTS, PROFILE, TOO_BIG, TRACE, Answer, Call, Job, execute

__all__ = ["KERNELS", "Result", "TargetError", "available", "build", "missing", "run", "Job", "Call", "Answer", "execute",
           "TRACE", "OUTPUTS", "PROFILE", "OPEN_ONLY", "TOO_BIG", "BAD_JOB"]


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
