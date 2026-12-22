"""Proof by splitting: depth first, lower half first, the same every time (DESIGN.md, section 14).

The certificate is the split tree in preorder. ("S", input, number, cut) splits one number of one input
(free states count after the inputs) into [lo, cut] and [cut + 1, hi]. ("B",) is a box that bounds
settle, ("E",) a box whose points are all run. check() replays it without the search.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from waggle.export.graph import Program

from .domains import MOST_POINTS, Box, Points
from .problem import CHUNK, Problem, points_of, volume
from .properties import Property


@dataclass(frozen=True, eq=False)
class Counterexample:
    """Stored numbers: the inputs, the free states, what the model put out and the class it answered."""

    inputs: tuple[np.ndarray, ...]
    state: tuple[np.ndarray, ...]
    outputs: tuple[np.ndarray, ...]
    answer: int | None


@dataclass(frozen=True)
class Verdict:
    """status: "proved", "false" or "unknown" (the budget ran out). points: inputs run exactly."""

    status: str
    counterexample: Counterexample | None
    certificate: tuple | None
    points: int
    nodes: int
    seconds: float


@dataclass
class _Budget:
    seconds: float
    nodes: int
    start: float
    used: int = 0
    points: int = 0

    def spent(self) -> bool:
        return self.used >= self.nodes or time.perf_counter() - self.start >= self.seconds

    def verdict(self, status: str, counterexample: Counterexample | None = None,
                certificate: tuple | None = None) -> Verdict:
        return Verdict(status, counterexample, certificate, self.points, self.used,
                       time.perf_counter() - self.start)

    def false(self, problem: Problem, columns: list[np.ndarray], row: int) -> Verdict:
        return self.verdict("false", Counterexample(*problem.answer(columns, row)))


def _search_points(problem: Problem, columns: list[np.ndarray], budget: _Budget) -> Verdict:
    for at in range(0, len(columns[0]), CHUNK):
        if budget.spent():
            return budget.verdict("unknown")
        chunk = [c[at:at + CHUNK] for c in columns]
        budget.used += 1
        row = problem.first_failure(chunk)
        budget.points += len(chunk[0]) if row is None else row + 1
        if row is not None:
            return budget.false(problem, chunk, row)
    return budget.verdict("proved", certificate=(("E",),))


def _enumerate(problem: Problem, low: np.ndarray, high: np.ndarray, budget: _Budget) -> Verdict | None:
    """Runs every point of a box: a verdict if one fails or time runs out, else None."""
    for rows in points_of(low, high):
        if time.perf_counter() - budget.start >= budget.seconds:
            return budget.verdict("unknown")
        columns = problem.split(rows)
        row = problem.first_failure(columns)
        budget.points += len(rows) if row is None else row + 1
        if row is not None:
            return budget.false(problem, columns, row)
    return None


CORNERS = 30    # random corners tried in every box, beside its centre and its two extreme corners


def _candidates(low: np.ndarray, high: np.ndarray, node: int) -> np.ndarray:
    """Points of a box worth running before it is split: its centre, its lowest and highest corner, and
    CORNERS corners drawn by a generator seeded with the node number, so the search stays the same every
    time. A counterexample of a near tie usually sits in a corner, where the centre never looks."""
    pick = np.random.default_rng(node).integers(0, 2, (CORNERS, len(low))).astype(bool)
    corners = np.where(pick, high, low)
    return np.vstack([low + (high - low) // 2, low, high, corners])


def _search_box(problem: Problem, box: Box, budget: _Budget, enumerate_below: int) -> Verdict:
    stack = [problem.limits(box)]
    tree: list[tuple] = []
    while stack:
        if budget.spent():
            return budget.verdict("unknown")
        low, high = stack.pop()
        budget.used += 1
        if problem.decided(low, high):
            tree.append(("B",))
            continue
        tried = problem.split(_candidates(low, high, budget.used))
        row = problem.first_failure(tried)
        budget.points += len(tried[0]) if row is None else row + 1
        if row is not None:
            return budget.false(problem, tried, row)
        if volume(low, high) <= enumerate_below:
            stop = _enumerate(problem, low, high, budget)
            if stop is not None:
                return stop
            tree.append(("E",))
            continue
        v = int(np.argmax(high - low))
        cut = int(low[v] + (high[v] - low[v]) // 2)
        tree.append(("S", *problem.place(v), cut))
        stack += [_narrowed(low, high, v, cut + 1, int(high[v])), _narrowed(low, high, v, int(low[v]), cut)]
    return budget.verdict("proved", certificate=tuple(tree))


def _narrowed(low: np.ndarray, high: np.ndarray, v: int, first: int, last: int) -> tuple:
    """A new box with number v between first and last."""
    a, b = low.copy(), high.copy()
    a[v], b[v] = first, last
    return a, b


def prove(program: Program, domain: Box | Points, prop: Property, *, state: str = "fresh",
          seconds: float = 60.0, nodes: int = 100_000, enumerate_below: int = 4096) -> Verdict:
    """Does `prop` hold for every input in `domain`? One call of the model, from a fresh state or from
    any state. `nodes` counts boxes (or chunks of points), `enumerate_below` is the largest box whose
    points are simply all run."""
    if not 1 <= enumerate_below <= MOST_POINTS:
        raise ValueError(f"enumerate_below is 1 to {MOST_POINTS:,}: check() runs no larger box point by point")
    problem = Problem(program, domain, prop, state)
    budget = _Budget(seconds, nodes, time.perf_counter())
    if isinstance(domain, Points):
        return _search_points(problem, domain.resolve(problem.program), budget)
    return _search_box(problem, domain, budget, enumerate_below)


def check(program: Program, domain: Box | Points, prop: Property, certificate: object,
          state: str = "fresh") -> bool:
    """Replays a certificate: the splits have to cover the box and every leaf has to hold."""
    problem = Problem(program, domain, prop, state)
    if not isinstance(certificate, (tuple, list)):
        return False
    if isinstance(domain, Points):
        columns = domain.resolve(problem.program)
        return list(certificate) == [("E",)] and all(
            problem.first_failure([c[at:at + CHUNK] for c in columns]) is None
            for at in range(0, len(columns[0]), CHUNK))
    boxes = [problem.limits(domain)]
    for entry in certificate:
        if not boxes or not isinstance(entry, (tuple, list)) or not entry:
            return False
        low, high = boxes.pop()
        if tuple(entry) == ("B",):
            if not problem.decided(low, high):
                return False
        elif tuple(entry) == ("E",):
            if volume(low, high) > MOST_POINTS or any(problem.first_failure(problem.split(rows)) is not None for rows in points_of(low, high)):
                return False
        elif len(entry) == 4 and entry[0] == "S" and all(isinstance(n, int) for n in entry[1:]):
            v, cut = problem.variable(entry[1], entry[2]), entry[3]
            if v is None or not low[v] <= cut < high[v]:
                return False
            boxes += [_narrowed(low, high, v, cut + 1, int(high[v])), _narrowed(low, high, v, int(low[v]), cut)]
        else:
            return False
    return not boxes
