"""Reads the log of a probe run, refuses one with other bytes than the twin, and writes the device table."""

from __future__ import annotations

import datetime
import json
from dataclasses import dataclass

from ..export.graph import DType, Op
from .fitting import fit

HEADER, TIMING_HEADER = "waggle-probe", "waggle-probe-time"


class LogError(ValueError):
    """The log can't be turned into a cost model."""


class MismatchError(LogError):
    """The chip's runtime gave other bytes than the Python twin."""


@dataclass(frozen=True)
class Sample:
    op: str
    dtype: str
    outputs: int
    terms: int
    calls: int
    ticks: int
    ok: bool


@dataclass(frozen=True)
class Log:
    hz: int
    samples: tuple[Sample, ...]
    run_overhead: int


@dataclass(frozen=True)
class Timing:
    hz: int
    repeat: int
    bytes: int
    ticks: int
    ok: bool


LONGEST = 20    # digits: a 64-bit counter needs 20


def _count(word: str, line: int) -> int:
    if not (word.isascii() and word.isdigit()):
        raise LogError(f"line {line}: '{word[:LONGEST]}' is not a whole number")
    if len(word) > LONGEST:
        raise LogError(f"line {line}: a number of {len(word)} digits; a log's numbers have at most {LONGEST}")
    return int(word)


def _block(text: str, magic: str) -> list[tuple[int, list[str]]]:
    """(line number, words) from the header to `end`. What a board prints around them is ignored."""
    lines = [(number, line.split()) for number, line in enumerate(text.splitlines(), 1)]
    lines = [(number, words) for number, words in lines if words]
    for start, (number, words) in enumerate(lines):
        if words[0] == magic:
            break
    else:
        other = TIMING_HEADER if magic == HEADER else HEADER
        if any(words[0] == other for _, words in lines):
            kind = "a timing log ('--time'), not a measurement log" if magic == HEADER else "not a timing log"
            raise LogError(f"this is {kind}: it has no '{magic}' line")
        raise LogError(f"no line starting with '{magic} 1'")
    if words[1:2] != ["1"]:
        raise LogError(f"line {number}: unknown log version, this waggle reads version 1")
    for end in range(start, len(lines)):
        if lines[end][1] == ["end"]:
            return lines[start:end]
    raise LogError("the log is cut off: there is no 'end' line")


def _fields(header: tuple[int, list[str]], names: tuple[str, ...]) -> list[int]:
    number, words = header
    pairs = [word.partition("=") for word in words[2:]]
    if tuple(name for name, _, _ in pairs) != names:
        raise LogError(f"line {number}: the header needs {', '.join(n + '=...' for n in names)}")
    values = [_count(value, number) for _, _, value in pairs]
    if values[0] < 1:
        raise LogError(f"line {number}: hz must be above zero")
    return values


def _sample(number: int, words: list[str]) -> Sample:
    if len(words) != 7:
        raise LogError(f"line {number}: a sample is 'OP DTYPE outputs terms calls ticks ok'")
    op, dtype = words[0], words[1]
    if op not in Op.__members__ or dtype not in DType.__members__:
        raise LogError(f"line {number}: unknown operation or dtype '{op} {dtype}'")
    outputs, terms, calls, ticks, ok = (_count(word, number) for word in words[2:])
    if ok > 1:
        raise LogError(f"line {number}: ok is 0 or 1")
    return Sample(op, dtype, outputs, terms, calls, ticks, ok == 1)


def _check_bytes(samples: tuple[Sample, ...]) -> None:
    wrong = [(i, s) for i, s in enumerate(samples) if not s.ok]
    if wrong:
        i, s = wrong[0]
        raise MismatchError(f"sample {i} ({s.op} {s.dtype}, outputs {s.outputs}, terms {s.terms}, calls {s.calls}) "
                            f"gives other bytes than the Python twin ({len(wrong)} of {len(samples)} do). This is a "
                            "bug in the port or the runtime: no cost model is written")


def parse(text: str) -> Log:
    """The measurement log. Raises LogError if it is malformed, MismatchError if any sample's bytes differ."""
    block = _block(text, HEADER)
    hz, expected = _fields(block[0], ("hz", "samples"))
    body = block[1:]
    if not body or body[-1][1][0] != "run-overhead" or len(body[-1][1]) != 2:
        raise LogError("there is no 'run-overhead TICKS' line before 'end'")
    overhead = _count(body[-1][1][1], body[-1][0])
    samples = tuple(_sample(number, words) for number, words in body[:-1])
    if len(samples) != expected or not samples:
        raise LogError(f"the header promises {expected} samples, the log has {len(samples)}")
    _check_bytes(samples)
    return Log(hz, samples, overhead)


def parse_time(text: str) -> Timing:
    """The log of a `--time` project."""
    block = _block(text, TIMING_HEADER)
    hz, repeat, size = _fields(block[0], ("hz", "repeat", "bytes"))
    if len(block) != 2 or block[1][1][0] != "ticks" or len(block[1][1]) != 3:
        raise LogError("a timing log has one line 'ticks T ok' before 'end'")
    number, words = block[1]
    ok = _count(words[2], number)
    if ok > 1:
        raise LogError(f"line {number}: ok is 0 or 1")
    return Timing(hz, repeat, size, _count(words[1], number), ok == 1)


def below_one_tick(log: Log) -> int:
    """Samples that were over before the timer moved. They can't be fitted."""
    return sum(1 for s in log.samples if s.ticks == 0)


def _entry(op: str, dtype: str, samples: list[Sample]) -> str:
    timed = [s for s in samples if s.ticks > 0]
    if timed:
        rows = [(s.outputs, s.terms, s.calls) for s in timed]
        (a, b, c, d), mean, worst = fit(rows, [s.ticks for s in timed])
    else:                        # all below one tick: one tick is the most they can have taken
        (a, b, c, d), mean, worst = (1.0, 0.0, 0.0, 0.0), 1.0, 1.0
    return (f'\n[[op]]\nop = "{op}"\ndtype = "{dtype}"\na = {a:.6g}\nb = {b:.6g}\nc = {c:.6g}\nd = {d:.6g}\n'
            f"mean_error = {mean:.4f}\nmax_error = {worst:.4f}\nsamples = {len(timed)}\n")


def _toml_string(text: str) -> str:
    return json.dumps(text, ensure_ascii=False)


def _header(log: Log, name: str, ram: int, file: int, title: str) -> str:
    machine = _toml_string(f"{name}, waggle probe, {log.hz:,} ticks per second, fewest of the repeats")
    return f'''# Written by `waggle probe read`. Do not edit by hand.
title = {_toml_string(title)}
clock_hz = {log.hz}                # ticks per second of the port's timer: "cycles" are these ticks
ram_bytes = {ram}
file_bytes = {file}
run_overhead_cycles = {log.run_overhead}

[sources]
clock_hz = "WAGGLE_PORT_HZ of the port"
ram_bytes = "given to waggle probe read (--ram)"
file_bytes = "given to waggle probe read (--file)"

[provenance]
date = "{datetime.date.today().isoformat()}"
machine = {machine}
samples = {len(log.samples)}
bit_exact = {len(log.samples)}
below_one_tick = {below_one_tick(log)}
'''


def table(log: Log, name: str, ram: int, file: int, title: str | None = None) -> str:
    """The text of a device table, in the schema of waggle/devices/ti84ce.toml."""
    if ram < 1 or file < 1:
        raise LogError("--ram and --file must be above zero")
    zero = below_one_tick(log)
    if 2 * zero > len(log.samples):
        raise LogError(f"the timer is too coarse: {zero} of {len(log.samples)} samples took less than one tick. "
                       "Use a faster timer in the port")
    groups: dict[tuple[str, str], list[Sample]] = {}
    for sample in log.samples:
        groups.setdefault((sample.op, sample.dtype), []).append(sample)
    entries = (_entry(op, dtype, samples) for (op, dtype), samples in groups.items())
    return _header(log, name, ram, file, title or name) + "".join(entries)
