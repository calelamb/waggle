"""Scan generated assembly for a compiler fault seen with ez80-clang (CE toolchain v15.0).

Copied from the Pico lab's kernel/check_ix.py (same authors). IX is the frame pointer; the fault overwrites all
or half of it with data and then still addresses the frame through it. The scan follows jumps, so a hit means some
path really does this. usage: check_ix.py file.s ...   Exit code 1 if there are suspect instructions.
"""
from __future__ import annotations

import re
import sys

FRAME, LOST, NONE = 1, 2, 0
SKIPPED = r"\.(local|global|type|size|section|p2align|balign|weak|hidden|ident)"


def functions(path):
    """(name, [(line number, instruction)]) for every function of an assembly file."""
    name, body = None, []
    with open(path, encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            line = line.split(";")[0].strip()
            if not line:
                continue
            start = re.match(r"^(_[\w.$]+):$", line)
            if start:
                if name:
                    yield name, body
                name, body = start[1], []
            elif name and not re.match(SKIPPED, line):
                body.append((number, line))
    if name:
        yield name, body


def _effect(op: str, state: int, at: int, number: int) -> tuple[int, int]:
    """What one instruction does to the frame pointer."""
    if re.match(r"add ix, ?sp", op):
        return FRAME, number
    if re.match(r"pop ix\b", op):
        return (NONE if state == LOST else state), at
    if re.match(r"(ld|lea|inc|dec|add) (ix|ixl|ixh)\b", op) and state == FRAME:
        return LOST, number
    return state, at


def check(body) -> dict:
    """{line number: (instruction, line that overwrote IX)} for one function."""
    labels = {line[:-1]: i for i, (_, line) in enumerate(body) if line.endswith(":")}
    seen, work, hits = [None] * (len(body) + 1), [(0, NONE, 0)], {}
    while work:
        i, state, at = work.pop()
        while i < len(body):
            if seen[i] is not None and seen[i] in (state, LOST):
                break
            seen[i] = state
            number, line = body[i]
            op = re.sub(r"\s+", " ", line)
            if state == LOST and re.search(r"\(ix ?[-+] ?\d+\)", op):
                hits[number] = (line, at)
            state, at = _effect(op, state, at, number)
            jump = re.match(r"(jp|jr|djnz) (?:(nz|z|nc|c|po|pe|p|m), ?)?(\.\w+)$", op)
            if jump and jump[3] in labels:
                work.append((labels[jump[3]], state, at))
                if not jump[2] and jump[1] != "djnz":
                    break
            elif re.match(r"(jp \(|ret$|rst )", op):
                if op.startswith("jp ("):    # computed jump: any block of this function
                    work += [(j, state, at) for label, j in labels.items() if "LBB" in label]
                break
            i += 1
    return hits


def suspects(path) -> list[str]:
    """One line of text for every suspect instruction of a file."""
    return [f"{path}:{number}: {name}: '{line}' uses the frame after line {at} overwrote IX"
            for name, body in functions(path) for number, (line, at) in sorted(check(body).items())]


if __name__ == "__main__":
    found = [text for path in sys.argv[1:] for text in suspects(path)]
    print("\n".join(found + [f"{len(found)} suspect instructions"]))
    sys.exit(bool(found))
