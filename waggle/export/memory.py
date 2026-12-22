"""Places in the arena, planned from how long each tensor lives."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .graph import Operation, Tensor

_ARENA = 0


def _root(index: int, aliases: Mapping[int, int]) -> int:
    seen = set()
    while index in aliases:
        if index in seen:
            raise ValueError(f"aliases of tensor {index} go in a circle")
        seen.add(index)
        index = aliases[index]
    return index


def lifetimes(
    tensors: Sequence[Tensor], ops: Sequence[Operation], inputs: Sequence[int], outputs: Sequence[int],
    aliases: Mapping[int, int],
) -> dict[int, tuple[int, int]]:
    """For each place in the arena: the first and last step that needs it (-1: before the first operation)."""
    written = {_root(i, aliases) for i in inputs}
    spans: dict[int, tuple[int, int]] = {}

    def touch(index: int, first: int, last: int) -> None:
        if tensors[index].kind != _ARENA:
            return
        root = _root(index, aliases)
        old = spans.get(root, (first, last))
        spans[root] = (min(old[0], first), max(old[1], last))

    for index in inputs:
        touch(index, -1, -1)
    for step, op in enumerate(ops):
        for index in op.inputs:
            # Read without ever being written: keep it apart from everything from the start.
            touch(index, step if _root(index, aliases) in written else -1, step)
        touch(op.output, step, step)
        written.add(_root(op.output, aliases))
    for index in outputs:
        touch(index, len(ops), len(ops))
    return spans


def plan_arena(
    tensors: Sequence[Tensor], ops: Sequence[Operation], inputs: Sequence[int], outputs: Sequence[int],
    aliases: Mapping[int, int] | None = None,
) -> tuple[dict[int, int], int]:
    """Offsets of all arena tensors and the size of the arena. Tensors alive together never overlap.

    Big tensors are placed first, each at the lowest free place (greedy, not proven to be optimal).
    """
    aliases = aliases or {}
    spans = lifetimes(tensors, ops, inputs, outputs, aliases)
    for index, tensor in enumerate(tensors):
        if tensor.kind == _ARENA and index not in aliases:
            spans.setdefault(index, (-1, -1))
    placed: list[tuple[int, int, tuple[int, int]]] = []
    offsets: dict[int, int] = {}
    for index in sorted(spans, key=lambda i: (-tensors[i].nbytes, spans[i], i)):
        first, last = spans[index]
        size, offset = tensors[index].nbytes, 0
        busy = sorted((start, end) for start, end, (a, b) in placed if a <= last and first <= b)
        for start, end in busy:
            if offset + size <= start:
                break
            offset = max(offset, end)
        offsets[index] = offset
        placed.append((offset, offset + size, spans[index]))
    total = max((end for _, end, _ in placed), default=0)
    for index, tensor in enumerate(tensors):
        if tensor.kind == _ARENA and index in aliases:
            offsets[index] = offsets[_root(index, aliases)]
    return offsets, total
