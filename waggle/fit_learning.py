"""How should the device learn? Learning settings tried on the twin, which learns the device's bytes.

`learning` compiles the model once per rate, learns a stand-in for what the device will see, mixed with
rehearsed examples of what it already knows, and measures on two held-out sets: the new kind (what it should
gain) and the kept kind (what it should not lose). The learn memory of every row is the one the device holds
after the same stream, byte for byte (DESIGN.md, sections 11 and 13), so a setting chosen here does there what
it did here. LAB.md, W-029: in example 04, rate 0.01 kept the printed digits within 2.3 points on four seeds
where 0.05 lost 5 to 8, at a cost of 6 to 16 points on the new hand.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from waggle import interp
from waggle.export import Learn, compile
from waggle.export.graph import Op, Program

Pair = tuple[np.ndarray, np.ndarray]


def mix(new: Pair, rehearse: Pair | None, printed: int, every: int) -> Pair:
    """The new examples in order, with `printed` rehearsed ones after every `every` new ones. The rehearsed
    examples are taken in turn and start again from the first when they run out."""
    xs, ys, k = [], [], 0
    for i, (x, y) in enumerate(zip(*new)):
        xs.append(x)
        ys.append(y)
        if rehearse is not None and printed > 0 and (i + 1) % every == 0:
            for _ in range(printed):
                xs.append(rehearse[0][k % len(rehearse[1])])
                ys.append(rehearse[1][k % len(rehearse[1])])
                k += 1
    return np.array(xs), np.array(ys)


def resample(data: Pair, rng: np.random.Generator) -> Pair:
    """As many examples as `data`, drawn from it with replacement, in a random order."""
    pick = rng.integers(0, len(data[1]), len(data[1]))
    return data[0][pick], data[1][pick]


@dataclass(frozen=True)
class LearnRow:
    """One setting. Accuracies are on the twin, before learning and after the whole stream; with several
    streams, `new_after` and `keep_after` are the worst of them, each on its own."""

    rate: float
    mix: tuple[int, int]            # rehearsed examples per new ones
    new_before: float
    new_after: float
    keep_before: float
    keep_after: float
    steps: int
    skipped: int                    # rows the device left as they were to keep the sum bound
    keeps: bool                     # lost at most `most_forgotten` of the kept kind
    program: Program                # the file to send, compiled with this rate
    block: bytes                    # the learn memory after the samples as given, as the device will hold it
    streams: int = 1                # the samples as given, then resamples of them (`resample`)


@dataclass(frozen=True)
class LearnResult:
    rows: tuple[LearnRow, ...]
    best: LearnRow | None           # the most gained on the new kind among the rows that keep their word
    most_forgotten: float

    def __str__(self) -> str:
        worst = f"; after: the worst of {self.rows[0].streams} streams" if self.rows and self.rows[0].streams > 1 else ""
        lines = [f"on-device learning, on the twin (the device learns these bytes); "
                 f"at most {self.most_forgotten:.3f} of the kept kind may be lost{worst}",
                 f"  {'rate':>7} {'mix':>5}  {'new: before -> after':>22}  {'kept: before -> after':>23}  {'steps':>6}"]
        for r in self.rows:
            mark = ">" if r is self.best else " "
            lines.append(f"{mark} {r.rate:>7.4f} {r.mix[0]:>2}:{r.mix[1]:<2}  {r.new_before:>9.3f} -> {r.new_after:.3f}"
                         f"   {r.keep_before:>9.3f} -> {r.keep_after:.3f}{'' if r.keeps else ' lost'}  {r.steps:>6}")
        lines.append("> the best: the most gained among the settings that keep the kept kind"
                     if self.best else "no setting keeps the kept kind within the bound")
        return "\n".join(lines)


def _right(program: Program, block: bytes | None, data: Pair) -> float:
    machine = interp.Interpreter(program)
    if block is not None:
        machine.learn_resume(block)
    argmax = program.ops[-1].code == Op.ARGMAX
    answers = [int(np.asarray(machine.run(x)).ravel()[0]) if argmax else int(np.asarray(machine.run(x)).argmax())
               for x in data[0]]
    return float(np.mean(np.array(answers) == np.asarray(data[1])))


def _pair(name: str, value: object) -> Pair:
    x, y = value
    x, y = np.asarray(x), np.asarray(y)
    if len(x) != len(y) or len(x) == 0:
        raise ValueError(f"{name}: inputs and classes have to be as many, and some")
    return x, y


def _check(layers: Sequence[str], rates: Sequence[float], mixes: Sequence[tuple[int, int]], passes: int,
           streams: int) -> None:
    if not layers:
        raise ValueError("name at least one layer to learn")
    if not rates or any(not 0 < r for r in rates):
        raise ValueError("give at least one rate, each above 0")
    if not mixes or any(len(m) != 2 or m[0] < 0 or m[1] < 1 for m in mixes):
        raise ValueError("each mix is (rehearsed, per new): rehearsed 0 or more, per new 1 or more")
    if passes < 1:
        raise ValueError("passes is 1 or more")
    if streams < 1:
        raise ValueError("streams is 1 or more")


def _learned(program: Program, stream: Pair, passes: int) -> interp.Interpreter:
    twin = interp.Interpreter(program)
    twin.learn_start()
    for _ in range(passes):
        for x, label in zip(*stream):
            twin.run(x)
            twin.learn(int(label))
    return twin


def _row(program: Program, rate: float, mixing: tuple[int, int], streams: Sequence[Pair], passes: int,
         tests: tuple[Pair, Pair], most_forgotten: float) -> LearnRow:
    new_test, keep_test = tests
    twins = [_learned(program, stream, passes) for stream in streams]
    blocks = [t.learn_block() for t in twins]
    new_after = min(_right(program, b, new_test) for b in blocks)
    keep_after = min(_right(program, b, keep_test) for b in blocks)
    keep_before = _right(program, None, keep_test)
    return LearnRow(rate, tuple(mixing), _right(program, None, new_test), new_after, keep_before, keep_after,
                    twins[0].steps, twins[0].skipped, keep_after >= keep_before - most_forgotten, program,
                    blocks[0], len(streams))


def learning(model, example, *, layers: Sequence[str], new: Pair, rehearse: Pair | None, new_test: Pair,
             keep_test: Pair, rates: Sequence[float] = (0.05, 0.02, 0.01),
             mixes: Sequence[tuple[int, int]] = ((1, 2), (1, 1)), passes: int = 3,
             most_forgotten: float = 0.03, argmax: bool = False, streams: int = 1, seed: int = 0) -> LearnResult:
    """Every rate with every mix. `model` is prepared and calibrated, as for export.compile; `layers` names
    the LINEAR layers that learn. `new` stands in for what the device will see, in that order; `rehearse` is
    mixed in, as in `mix`. The best keeps the kept kind within `most_forgotten` (a fraction) and gains most.

    streams: judge each setting by the worst of this many streams, the samples as given and `streams - 1`
    resamples of them (seeded by `seed`). One stream picks a setting at the edge of the bound, which a new
    stream can push over (LAB.md, W-031)."""
    _check(layers, rates, mixes, passes, streams)
    new, new_test, keep_test = _pair("new", new), _pair("new_test", new_test), _pair("keep_test", keep_test)
    rehearse = None if rehearse is None else _pair("rehearse", rehearse)
    rng = np.random.default_rng(seed)
    samples = [new] + [resample(new, rng) for _ in range(streams - 1)]
    rows = []
    for rate in rates:
        program = compile(model, example, argmax=argmax, learn=Learn(list(layers), lr=rate))
        for mixing in mixes:
            mixed = [mix(sample, rehearse, *mixing) for sample in samples]
            rows.append(_row(program, rate, mixing, mixed, passes, (new_test, keep_test), most_forgotten))
    kept = [r for r in rows if r.keeps]
    best = max(kept, key=lambda r: (r.new_after, r.keep_after, -r.rate)) if kept else None
    return LearnResult(tuple(rows), best, most_forgotten)


__all__ = ["LearnResult", "LearnRow", "learning", "mix", "resample"]
