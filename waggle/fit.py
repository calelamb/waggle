"""Which model is best for this chip and this budget? (DESIGN.md, section 15)

    from waggle import fit
    result = fit.search(build, fit.grid(hidden=[(8,), (16,)], weights=["int8", "int4"]),
                        train=loader, test=(x, y), example=x[:1], device="ti84ce",
                        budget=fit.Budget(ms=20, ram=4000, file=4096), epochs=6, fine=4, seed=0)
    print(result)
    result.best.program

Time, RAM and file size depend only on shapes and dtypes, so a candidate over budget is dropped before it is
trained. Accuracy is that of the compiled program on the integer twin: the answers the device would give.
The models are classifiers: they are trained with cross-entropy and answer with a class number.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import itertools
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from waggle import device as machines
from waggle import interp, nn, optim
from waggle.data import DataLoader
from waggle.export.checks import FormatError
from waggle.export.compile import compile as compile_model
from waggle.export.graph import Program
from waggle.export.learnblock import block_size
from waggle.export.lower_learn import Learn
from waggle.export.lower_scale import ExportError
from waggle.quant.formats import WEIGHT_LEVELS
from waggle.quant.prepare import calibrate, prepare
from waggle.tensor import Tensor, generator, no_grad

_QUANT_KEYS = ("weights", "keep")  # these go to quant.prepare, everything else to build
_CANNOT_COMPILE = (ExportError, FormatError)


@dataclass(frozen=True)
class Budget:
    """The most a candidate may take. None: no limit beyond the device's own.

    ms: time of one run. ram: bytes of arena, state and learn memory. file: bytes of the .wgl file.
    """

    ms: float | None = None
    ram: int | None = None
    file: int | None = None

    def __post_init__(self) -> None:
        for name in ("ms", "ram", "file"):
            value = getattr(self, name)
            if value is not None and not value > 0:
                raise ValueError(f"the budget for {name} has to be positive or None, not {value!r}")

    def __str__(self) -> str:
        parts = [f"ms <= {self.ms:.2f}" if self.ms is not None else "",
                 f"RAM <= {self.ram:,}" if self.ram is not None else "",
                 f"file <= {self.file}" if self.file is not None else ""]
        return ", ".join(p for p in parts if p) or "the device's limits only"


@dataclass(frozen=True)
class Row:
    """One candidate. None: not known, because it was not trained or does not compile."""

    config: dict
    accuracy: float | None          # the compiled program on the integer twin
    float_accuracy: float | None
    ms: float | None                # from the device model, see label
    label: str | None               # "measured" or "estimate"
    ram: int | None
    file: int | None
    fits: bool
    reason: str                     # why it does not fit, "" if it does
    seconds: float                  # spent on this candidate, on this computer
    program: Program | None         # trained and compiled; None for a candidate that was not trained
    holdout: float | None = None    # on the twin, on data the choice of `best` never saw (search(holdout=...))


@dataclass(frozen=True)
class Result:
    rows: tuple[Row, ...]           # in the order of the candidates
    front: tuple[Row, ...]          # Pareto-best in (accuracy, ms, file) among those that fit
    best: Row | None                # the most accurate that fits; then the faster, then the smaller
    budget: Budget
    title: str                      # the device

    def __str__(self) -> str:
        width = max(9, *(len(_describe(r.config)) for r in self.rows))
        held = f" {'held':>6}" if self._held else ""
        lines = [f"{self.title}; budget: {self.budget}",
                 f"  {'candidate':<{width}} {'twin':>6}{held} {'float':>6} {'ms':>9} {'time is':<8} {'RAM':>7} "
                 f"{'file':>7} {'sec':>6}  fits"]
        lines += [self._line(r, width) for r in self.rows]
        lines.append("* on the front, > the best" if self.best else "nothing fits the budget")
        if self._held:
            lines.append("twin: accuracy on `test`, which chose the best; held: on the held-out set, which chose nothing")
        return "\n".join(lines)

    @property
    def _held(self) -> bool:
        return any(r.holdout is not None for r in self.rows)

    def _line(self, r: Row, width: int) -> str:
        mark = ">" if r is self.best else "*" if any(r is f for f in self.front) else " "

        def cell(value: float | None, form: str, size: int) -> str:
            return f"{'-' if value is None else format(value, form):>{size}}"

        held = f" {cell(r.holdout, '.3f', 6)}" if self._held else ""
        return (f"{mark} {_describe(r.config):<{width}} {cell(r.accuracy, '.3f', 6)}{held} "
                f"{cell(r.float_accuracy, '.3f', 6)} {cell(r.ms, '.2f', 9)} {r.label or '-':<8} "
                f"{cell(r.ram, ',', 7)} {cell(r.file, ',', 7)} {r.seconds:>6.1f}  "
                f"{'yes' if r.fits else 'no: ' + r.reason}")


def grid(**lists: Sequence) -> list[dict]:
    """Every combination: grid(h=[8, 16], weights=["int8", "int4"]) is four configs, the first key slowest."""
    if not lists:
        raise ValueError("grid needs at least one list of choices")
    for name, choices in lists.items():
        if not isinstance(choices, (list, tuple)) or not choices:
            raise ValueError(f"grid: {name} needs a list of choices, not {choices!r}")
    return [dict(zip(lists, values)) for values in itertools.product(*lists.values())]


def _describe(config: dict) -> str:
    return " ".join(f"{name}={value}" for name, value in config.items())


def _canonical(value: Any) -> str:
    """A text for a value of a config that is the same in every process."""
    if isinstance(value, dict):
        return "{" + ",".join(f"{k!r}:{_canonical(value[k])}" for k in sorted(value)) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_canonical(v) for v in value) + "]"
    if isinstance(value, np.generic):
        value = value.item()
    if hasattr(value, "__qualname__"):
        return f"{value.__module__}.{value.__qualname__}"
    text = repr(value)
    if " at 0x" in text:
        raise ValueError(f"a config value needs a repr that stays the same between runs, not {text}")
    return text


def _cost_order(r: Row) -> tuple:
    return -r.accuracy, r.ms, r.file, _canonical(r.config)


def _eligible(rows: Iterable[Row]) -> list[Row]:
    return [r for r in rows if r.fits and r.accuracy is not None]


def _beats(a: Row, b: Row) -> bool:
    pairs = ((-a.accuracy, -b.accuracy), (a.ms, b.ms), (a.file, b.file))
    return all(x <= y for x, y in pairs) and any(x < y for x, y in pairs)


def pareto_front(rows: Iterable[Row]) -> tuple[Row, ...]:
    """The rows that fit and that no other is at least as good as in accuracy, time and size, and better once."""
    fitting = _eligible(rows)
    return tuple(sorted((r for r in fitting if not any(_beats(o, r) for o in fitting)), key=_cost_order))


def best_of(rows: Iterable[Row]) -> Row | None:
    """The most accurate row that fits; ties go to the faster, then the smaller, then the first by config."""
    return min(_eligible(rows), key=_cost_order, default=None)


@contextlib.contextmanager
def _seeded(*entropy: int) -> Iterator[None]:
    """Waggle's random generator starts from `entropy` inside, and is put back afterwards."""
    state = generator().bit_generator.state
    generator().bit_generator.state = np.random.default_rng(list(entropy)).bit_generator.state
    try:
        yield
    finally:
        generator().bit_generator.state = state


@dataclass(frozen=True)
class _Task:
    """What is the same for every candidate."""

    build: Callable[[dict], nn.Module]
    train: Iterable
    x: np.ndarray
    y: np.ndarray
    example: Any
    device: str
    budget: Budget
    epochs: int
    fine: int
    lr: float
    seed: int
    learn: Learn | None
    holdout: tuple[np.ndarray, np.ndarray] | None


@dataclass(frozen=True)
class _Cost:
    """What the shapes alone say about a compiled candidate."""

    ms: float
    label: str
    ram: int
    file: int
    reasons: tuple[str, ...]
    title: str


@dataclass(frozen=True)
class _Candidate:
    config: dict
    seed: int
    model: nn.Module
    cost: _Cost | None              # None: the untrained model did not compile
    seconds: float


def _loader_of(task: _Task, seed: int) -> Iterable:
    """The training data for one candidate. A DataLoader is copied and shuffles from the candidate's seed."""
    if not isinstance(task.train, DataLoader):
        return task.train
    loader = copy.copy(task.train)
    loader._rng = np.random.default_rng(seed)
    return loader


def _prepared(config: dict, model: nn.Module) -> nn.Module:
    return prepare(model, weights=config.get("weights", "int8"), keep=config.get("keep", ()))


def _compiled(task: _Task, small: nn.Module) -> Program:
    return compile_model(small.eval(), example=task.example, argmax=True, learn=task.learn)


def _cost_of(task: _Task, program: Program) -> _Cost:
    learning = block_size(program) if task.learn else 0
    report = machines.report(program, task.device, extra_ram=learning)
    budget, over = task.budget, []
    if budget.ms is not None and report.ms > budget.ms:
        over.append(f"one run takes {report.ms:.2f} ms, the budget is {budget.ms:.2f} ms")
    if budget.ram is not None and report.ram_bytes > budget.ram:
        over.append(f"needs {report.ram_bytes:,} bytes of RAM, the budget is {budget.ram:,}")
    if budget.file is not None and report.file_bytes > budget.file:
        over.append(f"the file has {report.file_bytes:,} bytes, the budget is {budget.file:,}")
    return _Cost(report.ms, report.label, report.ram_bytes, report.file_bytes, (*report.reasons, *over),
                 report.title)


def _check(task: _Task, config: dict) -> _Candidate:
    """Build, round, calibrate on one batch and compile, without any training, to see what it costs."""
    started = time.perf_counter()
    digest = hashlib.sha256(f"{task.seed}|{_canonical(config)}".encode()).digest()
    seed = int.from_bytes(digest[:8], "little")
    arguments = {k: v for k, v in config.items() if k not in _QUANT_KEYS}
    with _seeded(seed):
        try:
            model = copy.deepcopy(task.build(arguments))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"build failed for the config {config}: {error!r}") from error
    small = _prepared(config, model)
    calibrate(small, _loader_of(task, seed), batches=1)
    try:
        cost = _cost_of(task, _compiled(task, small))
    except _CANNOT_COMPILE:
        cost = None  # trained weights may compile: judged after training
    return _Candidate(config, seed, model, cost, time.perf_counter() - started)


def _train(model: nn.Module, loader: Iterable, epochs: int, lr: float) -> None:
    """Adam on cross-entropy, in place."""
    optimizer = optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(epochs):
        for x, y in loader:
            loss = nn.functional.cross_entropy(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    model.eval()


def _float_accuracy(model: nn.Module, x: np.ndarray, y: np.ndarray) -> float:
    with no_grad():
        return float((model(Tensor(x)).data.argmax(-1) == y).mean())


def _twin_accuracy(program: Program, x: np.ndarray, y: np.ndarray) -> float:
    """Exact: every test row through the integer interpreter, each from a fresh state."""
    machine = interp.Interpreter(program)
    correct = 0
    for values, target in zip(x, y):
        machine.reset()
        correct += int(machine.run(values)[0]) == int(target)
    return correct / len(y)


def _unfinished(candidate: _Candidate, reason: str, seconds: float) -> Row:
    cost = candidate.cost
    known = (cost.ms, cost.label, cost.ram, cost.file) if cost else (None, None, None, None)
    return Row(candidate.config, None, None, *known, False, reason, seconds, None)


def _finish(task: _Task, candidate: _Candidate) -> Row:
    """Train, round, fine-tune, compile and measure a candidate that is not already over budget."""
    if candidate.cost and candidate.cost.reasons:
        return _unfinished(candidate, "; ".join(candidate.cost.reasons), candidate.seconds)
    started = time.perf_counter()
    loader = _loader_of(task, candidate.seed)
    with _seeded(candidate.seed, 1):
        _train(candidate.model, loader, task.epochs, task.lr)
        in_float = _float_accuracy(candidate.model, task.x, task.y)
        small = _prepared(candidate.config, candidate.model)
        _train(small, loader, task.fine, task.lr)
    calibrate(small, loader)
    try:
        program = _compiled(task, small)
    except _CANNOT_COMPILE as error:
        spent = candidate.seconds + time.perf_counter() - started
        return replace(_unfinished(candidate, f"does not compile: {error}", spent), float_accuracy=in_float)
    cost = _cost_of(task, program)
    accuracy = _twin_accuracy(program, task.x, task.y)
    held = _twin_accuracy(program, *task.holdout) if task.holdout is not None else None
    return Row(candidate.config, accuracy, in_float, cost.ms, cost.label, cost.ram, cost.file, not cost.reasons,
               "; ".join(cost.reasons), candidate.seconds + time.perf_counter() - started, program, held)


def _configs(candidates: Iterable[dict]) -> list[dict]:
    """Copies of the configs, checked before anything is built."""
    configs = list(candidates)
    if not configs:
        raise ValueError("there are no candidates to search")
    for config in configs:
        if not isinstance(config, dict):
            raise ValueError(f"a candidate is a dict, not {config!r}")
        weights = config.get("weights", "int8")
        if weights not in WEIGHT_LEVELS:
            raise ValueError(f"config {config}: weights must be one of {', '.join(WEIGHT_LEVELS)}, not {weights!r}")
    return [dict(config) for config in configs]


def _pair(data: tuple[Any, Any], name: str) -> tuple[np.ndarray, np.ndarray]:
    x, y = (np.asarray(getattr(a, "data", a) if isinstance(a, Tensor) else a) for a in data)
    if not len(x) or len(x) != len(y):
        raise ValueError(f"{name} needs as many answers as inputs, got {len(x)} and {len(y)}")
    return x, y


def search(
    build: Callable[[dict], nn.Module], candidates: Iterable[dict], *, train: Iterable,
    test: tuple[Any, Any], example: Any, device: str = "ti84ce", budget: Budget = Budget(), epochs: int,
    fine: int, lr: float = 1e-2, seed: int = 0, learn: Learn | None = None,
    holdout: tuple[Any, Any] | None = None,
) -> Result:
    """Train and measure every candidate that the budget allows.

    build(config) returns a float nn.Module; it gets the config without "weights" and "keep", which go to
    quant.prepare. train: (x, y) batches that can be read many times. test: (x, y) with class numbers.
    example: one input with a batch in front. device: a name or a path that device.report takes.
    epochs in float, then `fine` epochs with rounded weights. learn: compile for learning on the device.
    holdout: (x, y) measured on the twin for every trained candidate but never used to choose; `best` is chosen
    on `test`, so its `test` accuracy is optimistic and its `holdout` accuracy is not.
    """
    configs = _configs(candidates)
    if iter(train) is train:
        raise ValueError("train can be read only once; give a DataLoader or a list of batches")
    x, y = _pair(test, "test")
    held = _pair(holdout, "holdout") if holdout is not None else None
    task = _Task(build, train, x, y, example, device, budget, epochs, fine, lr, seed, learn, held)
    checked = [_check(task, config) for config in configs]  # every bad config is found before any training
    rows = tuple(_finish(task, candidate) for candidate in checked)
    title = next((c.cost.title for c in checked if c.cost), str(device))
    return Result(rows, pareto_front(rows), best_of(rows), budget, title)


from waggle.fit_learning import (LearnResult, LearnRow, folds, learning, mix, per_pass,  # noqa: E402
                                 prediction_bound, resample)
