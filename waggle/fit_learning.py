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
from dataclasses import dataclass, replace

import numpy as np

from waggle import interp
from waggle.export import Learn, compile
from waggle.export.graph import Op, Program

Pair = tuple[np.ndarray, np.ndarray]
Rate = float | tuple[float, ...]   # a rate, or a rate per pass; the last one goes on


def per_pass(rate: float | Sequence[float], passes: int) -> list[float]:
    """The rate of each of `passes` passes: one rate for all, or one per pass with the last one going on."""
    rates = [float(rate)] if np.isscalar(rate) else [float(r) for r in rate]
    return [rates[min(i, len(rates) - 1)] for i in range(passes)]


def _rate_text(rate: float | tuple) -> str:
    return f"{rate:.4f}" if np.isscalar(rate) else ">".join(f"{r:g}" for r in rate)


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


def folds(data: Pair, k: int, rng: np.random.Generator) -> list[Pair]:
    """`data` shuffled and split into k parts that share no example, each repeated in order to the length
    of `data`, so a stream made from a part is as long as the stream made from all of it."""
    if not 1 <= k <= len(data[1]):
        raise ValueError(f"folds has to be from 1 to the number of samples ({len(data[1])}), not {k}")
    order = rng.permutation(len(data[1]))
    parts = np.array_split(order, k)
    return [(data[0][np.resize(part, len(order))], data[1][np.resize(part, len(order))]) for part in parts]


_folds = folds   # `learning` has an argument of the same name

# one-sided 95% quantiles of Student's t, by degrees of freedom
_T95 = {1: 6.314, 2: 2.920, 3: 2.353, 4: 2.132, 5: 2.015, 6: 1.943, 7: 1.895, 8: 1.860, 9: 1.833, 10: 1.812}


def prediction_bound(values: Sequence[float]) -> float:
    """The one-sided 95% upper prediction bound for one more value drawn like `values`:
    mean + t * sd * sqrt(1 + 1/n). One value has no spread to add and is returned as it is."""
    n = len(values)
    if n == 1:
        return float(values[0])
    t = _T95.get(n - 1, 1.645)
    return float(np.mean(values) + t * np.std(values, ddof=1) * np.sqrt(1 + 1 / n))


@dataclass(frozen=True)
class LearnRow:
    """One setting. Accuracies are on the twin, before learning and after the whole stream; with several
    streams, `new_after` and `keep_after` are the worst of them, each on its own. `forgets` is what the row
    is judged by: the worst loss of the kept kind, or with bound="predict" the larger of that and the 95%
    prediction bound of the loss over the streams."""

    rate: float | tuple             # a rate, or a rate per pass (see `per_pass`)
    mix: tuple[int, int]            # rehearsed examples per new ones
    new_before: float
    new_after: float
    keep_before: float
    keep_after: float
    steps: int
    skipped: int                    # rows the device left as they were to keep the sum bound
    keeps: bool                     # lost at most `most_forgotten` of the kept kind (and gained `least_gained`)
    program: Program                # the file to send, compiled with this rate
    block: bytes                    # the learn memory after the samples as given, as the device will hold it
    streams: int = 1                # the samples as given, then resamples (`resample`) and folds (`folds`)
    passes: int = 1
    forgets: float = 0.0            # the loss of the kept kind the row is judged by (a fraction)
    losses: tuple[float, ...] = ()  # the loss of the kept kind on each stream, the samples as given first
    programs: tuple = ()            # the program of each pass: with a schedule, one file per rate on the device
    gains: tuple[float, ...] = ()   # the gain on the new kind on each stream, the samples as given first


@dataclass(frozen=True)
class LearnResult:
    rows: tuple[LearnRow, ...]
    best: LearnRow | None           # the most gained on the new kind (samples as given) among the rows kept
    most_forgotten: float
    least_gained: float | None = None

    def __str__(self) -> str:
        worst = f"; after: the worst of {self.rows[0].streams} streams" if self.rows and self.rows[0].streams > 1 else ""
        lines = [f"on-device learning, on the twin (the device learns these bytes); "
                 f"at most {self.most_forgotten:.3f} of the kept kind may be lost{self._gain}{worst}",
                 f"  {'rate':>7} {'mix':>5} pass {'new: before -> after':>18}  {'kept: before -> after':>23}  "
                 f"{'judged by':>14}  {'steps':>6}"]
        for r in self.rows:
            mark = ">" if r is self.best else " "
            lines.append(f"{mark} {_rate_text(r.rate):>7} {r.mix[0]:>2}:{r.mix[1]:<2} x{r.passes} {r.new_before:>6.3f} -> "
                         f"{r.new_after:.3f}   {r.keep_before:>9.3f} -> {r.keep_after:.3f}  forgets {r.forgets:.3f}"
                         f"{'' if r.keeps else ' lost'}  {r.steps:>6}")
        lines.append("> the best: the most gained among the settings that keep the kept kind"
                     if self.best else f"no setting keeps the kept kind within the bound{self._gain}")
        return "\n".join(lines)

    @property
    def _gain(self) -> str:
        return "" if self.least_gained is None else f" and gains at least {self.least_gained:.3f} on the new kind"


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


def _check(layers: Sequence[str], rates: Sequence[float], mixes: Sequence[tuple[int, int]],
           passes: tuple[int, ...], streams: int, k: int, bound: str, least_gained: float | None) -> None:
    if not layers:
        raise ValueError("name at least one layer to learn")
    if not rates or any(np.ndim(r) > 1 or np.size(r) == 0 or not all(0 < x for x in np.ravel(r)) for r in rates):
        raise ValueError("give at least one rate, each above 0 (a rate per pass: a non-empty tuple of them)")
    if not mixes or any(len(m) != 2 or m[0] < 0 or m[1] < 1 for m in mixes):
        raise ValueError("each mix is (rehearsed, per new): rehearsed 0 or more, per new 1 or more")
    if not passes or any(p < 1 for p in passes):
        raise ValueError("passes is 1 or more, or a list of such counts")
    if streams < 1:
        raise ValueError("streams is 1 or more")
    if k < 0:
        raise ValueError("folds is 0 or more")
    if least_gained is not None and not 0 <= least_gained <= 1:
        raise ValueError(f"least_gained is a fraction from 0 to 1, or None, not {least_gained}")
    if bound not in ("worst", "predict", "pooled"):
        raise ValueError(f"bound is 'worst', 'predict' or 'pooled', not {bound!r}")
    if bound == "pooled" and streams + k < 2:
        raise ValueError("bound='pooled' needs more than one stream: give folds or streams")


def _checkpoints(programs: Sequence[Program], stream: Pair, passes: tuple[int, ...]) -> dict[int, tuple]:
    """Learns `stream` once with each of `programs` in turn (one a pass); after each pass in `passes`,
    (learn memory, steps, skipped rows). Between passes the learn memory goes on in the next pass's program,
    as wgl_learn_resume would take it on the device."""
    twin = interp.Interpreter(programs[0])
    twin.learn_start()
    seen = {}
    for done in range(1, max(passes) + 1):
        if programs[done - 1] is not twin.program:
            block, twin = twin.learn_block(), interp.Interpreter(programs[done - 1])
            twin.learn_resume(block)
        for x, label in zip(*stream):
            twin.run(x)
            twin.learn(int(label))
        if done in passes:
            seen[done] = (twin.learn_block(), twin.steps, twin.skipped)
    return seen


def _judge(programs: Sequence[Program], rate: Rate, mixing: tuple[int, int], passes: int, runs: list,
           tests: tuple[Pair, Pair], before: tuple[float, float], rule: tuple[str, float]) -> LearnRow:
    """One row from the learn memories of every stream after `passes` passes."""
    program = programs[0]   # every pass's program runs the learned weights alike
    (new_test, keep_test), (new_before, keep_before), (bound, most_forgotten) = tests, before, rule
    blocks = [run[passes][0] for run in runs]
    kept = [_right(program, b, keep_test) for b in blocks]
    losses = [keep_before - k for k in kept]
    forgets = max(losses) if bound == "worst" else max(max(losses), prediction_bound(losses))
    _, steps, skipped = runs[0][passes]
    gains = [_right(program, b, new_test) - new_before for b in blocks]
    return LearnRow(rate, tuple(mixing), new_before, new_before + min(gains),
                    keep_before, min(kept), steps, skipped, forgets <= most_forgotten, program, blocks[0],
                    len(blocks), passes, forgets, tuple(losses), tuple(programs[:passes]),
                    tuple(gains))


Z95 = 1.645   # one-sided 95% of the normal: the pooled spread is measured from many differences


def _pooled(rows: list[LearnRow], most_forgotten: float) -> list[LearnRow]:
    """Each row judged by its loss on the stream as given plus Z95 times the spread of every other stream's
    loss around its row's given stream, pooled over all rows (LAB.md, W-035: alike across rows)."""
    diffs = [loss - r.losses[0] for r in rows for loss in r.losses[1:]]
    spread = float(np.sqrt(np.mean(np.square(diffs))))
    judged = [r.losses[0] + Z95 * spread for r in rows]
    return [replace(r, forgets=f, keeps=f <= most_forgotten) for r, f in zip(rows, judged)]


def learning(model, example, *, layers: Sequence[str], new: Pair, rehearse: Pair | None, new_test: Pair,
             keep_test: Pair, rates: Sequence[float] = (0.05, 0.02, 0.01),
             mixes: Sequence[tuple[int, int]] = ((1, 2), (1, 1)), passes: int | Sequence[int] = 3,
             most_forgotten: float = 0.03, argmax: bool = False, streams: int = 1, folds: int = 0,
             bound: str = "worst", least_gained: float | None = None, seed: int = 0) -> LearnResult:
    """Every rate with every mix. `model` is prepared and calibrated, as for export.compile; `layers` names
    the LINEAR layers that learn. `new` stands in for what the device will see, in that order; `rehearse` is
    mixed in, as in `mix`. The best keeps the kept kind within `most_forgotten` (a fraction) and gains most.

    streams: judge each setting by the worst of this many streams, the samples as given and `streams - 1`
    resamples of them (seeded by `seed`). One stream picks a setting at the edge of the bound, which a new
    stream can push over (LAB.md, W-031).
    folds: k more streams, from `folds` of the samples (they share no sample with each other).
    rates: each a rate, or a tuple of rates, one per pass (the last goes on): the learn memory goes on from
    pass to pass in a program compiled at that pass's rate, so on the device it is one file per rate.
    passes: a count, or several; each is a row, read from one run that learns max(passes) times.
    bound: "worst" keeps a row if its worst loss of the kept kind is within `most_forgotten`; "predict" also
    needs the 95% prediction bound of that loss over the streams to be within it (`prediction_bound`);
    "pooled" judges the loss on the samples as given plus 1.645 times the spread of the other streams around
    it, measured over all rows at once.
    least_gained: if given, a row is kept only if it also gains this much on the new kind on the samples as
    given, so the tool says no rather than pick a setting that keeps the old kind and learns too little.
    The gain is judged, and `best` ranked, on the samples as given: a new stream lands near it (LAB.md, W-039:
    -0.7 points, sd 2.2), where folds, learning from a part of the samples, gain far less on the new kind."""
    counts = (passes,) if isinstance(passes, int) else tuple(passes)
    _check(layers, rates, mixes, counts, streams, folds, bound, least_gained)
    new, new_test, keep_test = _pair("new", new), _pair("new_test", new_test), _pair("keep_test", keep_test)
    rehearse = None if rehearse is None else _pair("rehearse", rehearse)
    rng = np.random.default_rng(seed)
    samples = [new] + [resample(new, rng) for _ in range(streams - 1)]
    samples += [] if folds == 0 else _folds(new, folds, rng)
    rows = []
    made: dict[float, Program] = {}

    def program_for(lr: float) -> Program:
        if lr not in made:
            made[lr] = compile(model, example, argmax=argmax, learn=Learn(list(layers), lr=lr))
        return made[lr]

    for rate in rates:
        rate = rate if np.isscalar(rate) else tuple(float(r) for r in rate)
        programs = [program_for(lr) for lr in per_pass(rate, max(counts))]
        before = (_right(programs[0], None, new_test), _right(programs[0], None, keep_test))
        for mixing in mixes:
            runs = [_checkpoints(programs, mix(sample, rehearse, *mixing), counts) for sample in samples]
            rows += [_judge(programs, rate, mixing, n, runs, (new_test, keep_test), before, (bound, most_forgotten))
                     for n in counts]
    rows = _pooled(rows, most_forgotten) if bound == "pooled" else rows
    if least_gained is not None:
        rows = [replace(r, keeps=r.keeps and r.gains[0] >= least_gained) for r in rows]
    kept = [r for r in rows if r.keeps]
    best = max(kept, key=lambda r: (r.gains[0], r.keep_after, -r.passes, -per_pass(r.rate, 1)[0])) if kept else None
    return LearnResult(tuple(rows), best, most_forgotten, least_gained)


__all__ = ["LearnResult", "LearnRow", "folds", "learning", "mix", "per_pass", "prediction_bound", "resample"]
