"""The jobs the harness (targets/ti84ce/harness/main.c) reads, the results it leaves, and the emulator run.

The jobs that learn, and what they leave behind, are in _ti84ce_learn.py.
"""

from __future__ import annotations

import re
import struct
import subprocess
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path

from ._ti84ce_build import FLASH_BYTES, Build, TargetError, emulator
from ._ti84ce_learn import GUARD, LEARN, Guarded, Step, read_learning

TRACE, OUTPUTS, PROFILE, OPEN_ONLY = 1, 2, 4, 8
TOO_BIG, BAD_JOB = 200, 201
DONE = 0x57474C44
JOBS_AT = 0x100000
RESULTS_AT = 0xD06000
RESULTS_BYTES = 0xDFD8
CHUNK = 4096


@dataclass(frozen=True)
class Job:
    model: bytes
    calls: tuple[bytes, ...] = ()      # the inputs of each call, joined
    flags: int = OUTPUTS
    repeat: int = 1
    n_outputs: int = 0
    examples: int = 0                  # LEARN: how many examples, GUARD: how many guarded calls

    def pack(self) -> bytes:
        sizes = {len(c) for c in self.calls} or {0}
        if len(sizes) != 1:
            raise ValueError("every call of a job needs inputs of the same size")
        head = struct.pack("<BBHII", self.flags, len(self.calls), self.repeat, len(self.model), sizes.pop())
        return head + self.model + b"".join(self.calls)


@dataclass
class Call:
    error: int = 0
    cycles: int = 0                    # all repeats together; with TRACE or PROFILE, the sum of the steps
    steps: list[int] = field(default_factory=list)        # PROFILE: cycles of each operation
    trace: list[bytes] = field(default_factory=list)      # TRACE: what each operation wrote
    outputs: list[bytes] = field(default_factory=list)


@dataclass
class Answer:
    reason: int
    calls: list[Call]
    start: int = 0                     # LEARN and GUARD: what wgl_learn_start answered
    steps: list[Step] = field(default_factory=list)       # LEARN: one per example
    guards: list[Guarded] = field(default_factory=list)   # GUARD: one per guarded call
    block: bytes = b""                 # LEARN: the learn memory after the last example


class _Reader:
    def __init__(self, data: bytes) -> None:
        self.data, self.at = data, 0

    def take(self, n: int) -> bytes:
        if self.at + n > len(self.data):
            raise TargetError("the results of the harness end too early")
        self.at += n
        return self.data[self.at - n:self.at]

    def number(self, n: int) -> int:
        return int.from_bytes(self.take(n), "little")


def _read_block(r: _Reader) -> bytes:
    return r.take(r.number(4))


def _read_call(r: _Reader, job: Job) -> Call:
    call = Call(error=r.number(1), cycles=r.number(4))
    done = r.number(2)
    if job.flags & (TRACE | PROFILE):
        for _ in range(done):
            if job.flags & PROFILE:
                call.steps.append(r.number(4))
            if job.flags & TRACE:
                call.trace.append(_read_block(r))
    if job.flags & OUTPUTS:
        call.outputs = [_read_block(r) for _ in range(job.n_outputs)]
    return call


def parse(data: bytes, jobs: list[Job]) -> list[Answer]:
    r = _Reader(data)
    answers = []
    for job in jobs:
        reason = r.number(1)
        ran = reason == 0 and not job.flags & OPEN_ONLY
        if ran and job.flags & (LEARN | GUARD):
            answers.append(Answer(reason, [], *read_learning(r, job)))
        else:
            answers.append(Answer(reason, [_read_call(r, job) for _ in job.calls] if ran else []))
    return answers


class _Emulator:
    """cemu-headless, told one command per line. A watchdog kills it if it stops answering."""

    def __init__(self, rom: Path, seconds: float) -> None:
        self.process = subprocess.Popen([str(emulator()), "--rom", str(rom)], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.watchdog = threading.Timer(seconds, self.process.kill)
        self.watchdog.start()
        if not self.process.stdout.readline().startswith("CEMU_HEADLESS_READY"):
            self.close()
            raise TargetError("the emulator did not start")

    def tell(self, command: str) -> str:
        try:
            self.process.stdin.write(command + "\n")
            line = self.process.stdout.readline().strip()
        except OSError as error:
            raise TargetError(f"the emulator stopped at '{command}': {error}") from error
        if not line.startswith("OK"):
            raise TargetError(f"the emulator answered '{line}' to '{command}' (killed after its time limit?)")
        return line

    def peek(self, address: int, count: int) -> bytes:
        parts = []
        while count:
            n = min(count, CHUNK)
            parts.append(bytes.fromhex(self.tell(f"peek {address:06X} {n}").split()[2]))
            address, count = address + n, count - n
        return b"".join(parts)

    def close(self) -> None:
        self.watchdog.cancel()
        self.process.kill()
        self.process.wait()
        self.process.stdin.close()
        self.process.stdout.close()


def _image(build: Build, blob: bytes) -> bytes:
    if JOBS_AT + len(blob) > FLASH_BYTES:
        raise TargetError(f"the models and inputs take {len(blob):,} bytes, more than the flash has room for")
    rom = bytearray(build.flash.ljust(FLASH_BYTES, b"\xff"))
    rom[JOBS_AT:JOBS_AT + len(blob)] = blob
    return bytes(rom)


def _wait(machine: _Emulator, limit_ms: int) -> None:
    spent, step = 0, 100
    while "halted=1" not in machine.tell("regs"):
        if spent >= limit_ms:
            raise TargetError(f"the program has not halted after {limit_ms / 1000:.0f} emulated seconds: "
                              + machine.tell("regs"))
        machine.tell(f"run {step}")
        spent, step = spent + step, min(2 * step, 5000)


def execute_raw(build: Build, blob: bytes, limit_ms: int = 600_000, wall: float = 900.0) -> tuple[bytes, dict]:
    """Puts `blob` in flash where the harness reads it, runs, and returns what the harness left behind its mark.

    The second value says what the emulator reports about the run, and the timer overhead.
    """
    with tempfile.TemporaryDirectory(prefix="waggle-rom-") as folder:
        rom = Path(folder) / "stub.rom"
        rom.write_bytes(_image(build, blob))
        machine = _Emulator(rom, wall)
        try:
            _wait(machine, limit_ms)
            head = machine.peek(RESULTS_AT, 8)
            if int.from_bytes(head[:4], "little") != DONE:
                raise TargetError("the program stopped without finishing: a crash, or the results did not fit")
            data = machine.peek(RESULTS_AT + 8, RESULTS_BYTES - 8)
            info = {"status": machine.tell("status"), "stats": _stats(machine.tell("stats")),
                    "timer_overhead": int.from_bytes(head[4:], "little")}
        finally:
            machine.close()
    return data, info


def execute(build: Build, jobs: list[Job], limit_ms: int = 600_000, wall: float = 900.0) -> tuple[list[Answer], dict]:
    """Runs the jobs in one emulator run. Returns the answers and what the emulator says about the run."""
    blob = struct.pack("<H", len(jobs)) + b"".join(job.pack() for job in jobs)
    data, info = execute_raw(build, blob, limit_ms, wall)
    return parse(data, jobs), info


def _stats(line: str) -> dict:
    return {name: int(value) for name, value in re.findall(r"([\w-]+)=(-?\d+)", line)}
