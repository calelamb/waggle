"""`waggle probe make` and `waggle probe read`.

`add_command` hangs `probe` into the `waggle` command; `python -m waggle.probe.cli make DIR` works on its own.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from . import make, read

TEXT = "measure a chip: a C project to build and run there, and a cost model from what it prints"


def _fail(message: object, code: int = 2) -> int:
    print(f"waggle: {message}", file=sys.stderr)
    return code


def cmd_make(args: argparse.Namespace) -> int:
    try:
        if args.time:
            done = make.write_timing_project(args.folder, args.time, args.repeat)
        else:
            done = make.write_project(args.folder, args.samples, args.seed, args.repeat, args.ram)
    except (ValueError, OSError) as error:
        return _fail(f"no project: {error}")
    print(f"wrote {args.folder}: {done.samples} programs, {done.const_bytes:,} bytes of const data (flash), "
          f"{done.memory_bytes:,} bytes of static memory")
    print(f"next: {Path(args.folder) / 'README.md'}")
    return 0


def cmd_read(args: argparse.Namespace) -> int:
    out = Path(args.output or f"{args.name}.toml")
    try:
        log = read.parse(Path(args.log).read_text(errors="replace"))
        out.write_text(read.table(log, args.name, args.ram, args.file, args.title))
    except read.MismatchError as error:
        return _fail(f"refused: {error}", 1)
    except (read.LogError, OSError) as error:
        return _fail(f"{args.log}: {error}")
    print(f"wrote {out}: {len(log.samples)} samples, all with the twin's bytes")
    if read.below_one_tick(log):
        print(f"{read.below_one_tick(log)} samples took less than one tick and are not in the fit")
    print(f"next: waggle report MODEL.wgl --device {out}")
    return 0


def _configure(parser: argparse.ArgumentParser) -> None:
    commands = parser.add_subparsers(title="commands", required=True, metavar="COMMAND")
    maker = commands.add_parser("make", help="write the C project")
    maker.add_argument("folder", metavar="DIR")
    maker.add_argument("--samples", type=int, default=30, help="programs for each operation and dtype")
    maker.add_argument("--seed", type=int, default=0)
    maker.add_argument("--repeat", type=int, default=5, help="runs of each program; the fewest ticks count")
    maker.add_argument("--ram", type=int, default=16384, help="most bytes of working memory a sample may need")
    maker.add_argument("--time", metavar="MODEL.wgl", help="instead: time whole runs of this model")
    maker.set_defaults(function=cmd_make)
    reader = commands.add_parser("read", help="turn the log into a device table")
    reader.add_argument("log", metavar="LOG")
    reader.add_argument("--name", required=True, help="short name of the chip")
    reader.add_argument("--ram", type=int, required=True, help="bytes of RAM a program can use")
    reader.add_argument("--file", type=int, required=True, help="bytes of the largest model file")
    reader.add_argument("--title", help="one line that says what the chip is")
    reader.add_argument("-o", "--output", metavar="NAME.toml")
    reader.set_defaults(function=cmd_read)


def add_command(commands: argparse._SubParsersAction) -> None:
    """Adds `probe` to the subcommands of `waggle`."""
    _configure(commands.add_parser("probe", help=TEXT, description=TEXT))


def main(argv: Sequence[str] | None = None) -> int:
    """The arguments after `waggle probe`."""
    parser = argparse.ArgumentParser(prog="waggle probe", description=TEXT)
    _configure(parser)
    args = parser.parse_args(argv)
    return args.function(args)


if __name__ == "__main__":
    sys.exit(main())
