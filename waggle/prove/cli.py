"""The command `waggle prove` (DESIGN.md, section 14).

Exit status: 0 all proved, 1 any refuted, 2 the question could not be asked, 3 any unknown.
"""
from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from waggle.export import FormatError, load
from waggle.export.graph import Program
from waggle.interp import quantize_input

from .batch import run_batch
from .bounds import class_tensor
from .domains import Box, Points
from .properties import Class, Never, Property, Range
from .search import Verdict, prove

SHOWN = 3    # counterexamples printed


def _rows_of(path: str, program: Program) -> np.ndarray:
    """The stored numbers of X.npy as [N, *shape]."""
    if len(program.inputs) != 1:
        raise ValueError(f"--around takes a model with one input, this one has {len(program.inputs)}")
    t = program.tensors[program.inputs[0]]
    array = np.load(path, allow_pickle=False)
    if array.shape == t.shape:
        array = array[None]
    if array.shape[1:] != t.shape or not len(array):
        raise ValueError(f"{path} has shape {array.shape}, the model takes rows of {t.shape}")
    return quantize_input(array, t.dtype, t.scale)


def _given_property(args: argparse.Namespace) -> Property | None:
    if args.klass is not None:
        return Class(args.klass)
    if args.never is not None:
        return Never(args.never)
    if args.range is not None:
        return Range(args.range[0], args.range[1], args.output)
    if args.output:
        raise ValueError("--output goes with --range")
    return None


def own_answer(program: Program, row: np.ndarray) -> int:
    """The class the model itself gives for one input."""
    logits = run_batch(program, [row[None]], [], [class_tensor(program)], 1)[0]
    return int(logits[0].argmax())


def _questions(args: argparse.Namespace, program: Program) -> list[tuple]:
    """(set of inputs, property) for every proof the command asks for."""
    prop = _given_property(args)
    if args.all:
        if args.eps is not None or args.flips is not None:
            raise ValueError("--eps and --flips go with --around")
        if prop is None:
            raise ValueError("--all needs --never, --range or --class")
        return [(Box.all(program), prop)]
    if (args.eps is None) == (args.flips is None):
        raise ValueError("--around needs --eps or --flips")
    rows = _rows_of(args.around, program)
    low = int(rows.min()) if args.low is None else args.low
    high = int(rows.max()) if args.high is None else args.high
    questions = []
    for row in rows:
        domain = Box.around(program, row, args.eps) if args.flips is None \
            else Points.flips(row, args.flips, low, high)
        asked = prop if prop is not None else Class(own_answer(program, row))
        questions.append((domain, asked))
    return questions


def _describe(number: int, verdict: Verdict) -> str:
    found = verdict.counterexample
    inputs = " ".join(np.array2string(a, separator=",", threshold=80).replace("\n", "") for a in found.inputs)
    says = f"answers {found.answer}" if found.answer is not None else f"puts out {found.outputs[0].tolist()}"
    state = f", state {[a.tolist() for a in found.state]}" if found.state else ""
    return f"counterexample for row {number}: input {inputs}{state}, the model {says}"


def cmd_prove(args: argparse.Namespace) -> int:
    try:
        program = load(args.model)
        if args.save and len(program.inputs) != 1:
            raise ValueError("--save takes a model with one input")
        verdicts = [prove(program, domain, prop, state="any" if args.any_state else "fresh",
                          seconds=args.seconds, nodes=args.nodes)
                    for domain, prop in _questions(args, program)]
        refuted = [(n, v) for n, v in enumerate(verdicts) if v.status == "false"]
        if args.save:
            shape = program.tensors[program.inputs[0]].shape
            found = [v.counterexample.inputs[0] for _, v in refuted]
            np.save(args.save, np.stack(found) if found else np.zeros((0, *shape), dtype=np.int8))
    except (OSError, ValueError, FormatError) as error:
        print(f"waggle prove: {error}", file=sys.stderr)
        return 2
    count = {s: sum(v.status == s for v in verdicts) for s in ("proved", "false", "unknown")}
    print(f"{count['proved']} proved, {count['false']} refuted, {count['unknown']} unknown "
          f"({sum(v.points for v in verdicts):,} inputs run, {sum(v.seconds for v in verdicts):.2f} s)")
    for number, verdict in refuted[:SHOWN]:
        print(_describe(number, verdict))
    return 1 if count["false"] else 3 if count["unknown"] else 0


def add_command(commands: argparse._SubParsersAction) -> None:
    """Adds `prove` to the subcommands of `waggle`."""
    text = "prove what a model does on every input in a set"
    sub = commands.add_parser("prove", help=text, description=text)
    sub.set_defaults(function=cmd_prove)
    sub.add_argument("model", metavar="MODEL.wgl", type=Path)
    where = sub.add_mutually_exclusive_group(required=True)
    where.add_argument("--around", metavar="X.npy", help="one proof for each row of X")
    where.add_argument("--all", action="store_true", help="every input the device can be given")
    near = sub.add_mutually_exclusive_group()
    near.add_argument("--eps", type=int, help="every number may be this many stored steps away")
    near.add_argument("--flips", type=int, help="up to this many places change between --low and --high")
    sub.add_argument("--low", type=int, help="stored number of an off place (default: the smallest in X)")
    sub.add_argument("--high", type=int, help="stored number of an on place (default: the largest in X)")
    what = sub.add_mutually_exclusive_group()
    what.add_argument("--class", dest="klass", type=int, metavar="C",
                      help="the answer is C (default with --around: the model's own answer at that row)")
    what.add_argument("--never", type=int, metavar="C", help="the answer is never C")
    what.add_argument("--range", type=int, nargs=2, metavar=("LO", "HI"), help="an output stays in this range")
    sub.add_argument("--output", type=int, default=0, metavar="I", help="which output --range means")
    sub.add_argument("--seconds", type=float, default=60.0, help="time for each proof")
    sub.add_argument("--nodes", type=int, default=100_000, help="boxes for each proof")
    sub.add_argument("--any-state", action="store_true", help="every state the model could be in, not a fresh one")
    sub.add_argument("--save", metavar="CX.npy", help="keep the counterexamples")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="waggle")
    add_command(parser.add_subparsers(required=True, metavar="COMMAND"))
    try:
        args = parser.parse_args(argv)
    except SystemExit as stop:
        return int(stop.code or 0)
    return args.function(args)


if __name__ == "__main__":
    sys.exit(main())
