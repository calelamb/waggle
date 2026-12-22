"""Will a model fit, and how long does one run take? Answers from cycles measured on the emulated processor.

    from waggle import device
    print(device.report(program, "ti84ce"))

The cost of one operation is  cycles = a + b * outputs + c * terms + d * calls,  with a, b, c, d fitted per
operation and dtype to measurements (waggle/devices/<name>.toml says how and when). "terms" are multiply-adds or
table lookups, "calls" the inner loops that have to be set up (window rows, softmax rows).
"""

from __future__ import annotations

import functools
import tomllib
from dataclasses import dataclass
from pathlib import Path

from .export.fileformat import from_bytes
from .export.graph import CAUSAL, DType, Op, Operation, Program

DEVICES = Path(__file__).with_name("devices")
WEIGHTED = (Op.LINEAR, Op.CONV2D, Op.DWCONV2D, Op.EMBED, Op.EMBED_SUM)  # the second input holds the weights
REQUIRED = ("title", "clock_hz", "ram_bytes", "run_overhead_cycles", "provenance")


def devices() -> list[str]:
    """The names that `report` knows."""
    return sorted(path.stem for path in DEVICES.glob("*.toml"))


def _path_of(device: str | Path) -> Path:
    """The table of a known name, or else of a path to a .toml file."""
    if str(device) in devices():
        return (DEVICES / f"{device}.toml").resolve()
    path = Path(device)
    if path.suffix != ".toml":
        raise ValueError(f"unknown device '{device}'; known: {', '.join(devices()) or 'none'}, "
                         "or give the path to a .toml file (waggle probe writes one)")
    if not path.is_file():
        raise ValueError(f"no device table: there is no file '{device}'")
    return path.resolve()


@functools.lru_cache(maxsize=None)
def _read(path: Path) -> dict:
    with path.open("rb") as f:
        table = tomllib.load(f)
    missing = [key for key in REQUIRED if key not in table]
    if "file_bytes" not in table and "appvar_bytes" not in table:
        missing.append("file_bytes")
    if missing:
        raise ValueError(f"{path} is no device table: it has no {', '.join(missing)}")
    return table


def load(device: str | Path) -> dict:
    """The table of a device: a known name, or a path to a .toml file."""
    return _read(_path_of(device))


def dtype_of(program: Program, op: Operation) -> str:
    """The dtype that decides the speed: of the weights, or else of the first input."""
    index = op.inputs[1] if op.code in WEIGHTED else op.inputs[0]
    return DType(program.tensors[index].dtype).name


def _window(size: int, kernel: int, stride: int, pad: int, places: int) -> int:
    """Rows (or columns) of the window that lie on the picture, summed over every place of the window."""
    return sum(max(0, min(size - (i * stride - pad), kernel) - max(0, pad - i * stride)) for i in range(places))


def _convolution(program: Program, op: Operation, out: tuple) -> tuple[int, int]:
    h, w, c = program.tensors[op.inputs[0]].shape
    shape = program.tensors[op.inputs[1]].shape
    kh, kw = shape[1], shape[2]
    stride, pad = op.params[0], op.params[1]
    rows, columns = _window(h, kh, stride, pad, out[0]), _window(w, kw, stride, pad, out[1])
    deep = 1 if op.code == Op.DWCONV2D else c
    return rows * columns * deep * out[2], rows * out[1] * out[2]


def features(program: Program, op: Operation) -> tuple[int, int, int]:
    """(outputs, terms, calls) of one operation, from the shapes alone."""
    shapes = [program.tensors[i].shape for i in op.inputs]
    out = program.tensors[op.output]
    n = out.count
    if op.code == Op.LINEAR:
        return n, n * shapes[0][-1], 0
    if op.code == Op.EMBED:
        return n, shapes[0][0], 0
    if op.code == Op.EMBED_SUM:
        return n, shapes[0][0] * n, 0
    if op.code == Op.CONCAT:
        return n, (n // out.shape[-1]) * len(op.inputs), 0
    if op.code in (Op.CONV2D, Op.DWCONV2D):
        return (n, *_convolution(program, op, out.shape))
    if op.code in (Op.MAXPOOL2D, Op.AVGPOOL2D):
        size = op.params[0]
        return n, n * size * size, n * size
    if op.code == Op.MATMUL:
        return n, n * shapes[0][1], 0
    if op.code == Op.WSUM:
        return n, n * shapes[0][1], 0
    if op.code == Op.SOFTMAX:
        width = shapes[0][-1]
        rows = shapes[0][0] if len(shapes[0]) == 2 else 1
        counted = sum(min(r + 1, width) for r in range(rows)) if op.flags & CAUSAL else n
        return n, counted, rows
    if op.code == Op.ARGMAX:
        return n, program.tensors[op.inputs[0]].count, 0
    if op.code == Op.COPY:
        return program.tensors[op.output].nbytes, 0, 0
    return n, 0, 0


@dataclass(frozen=True)
class Row:
    index: int
    op: str
    dtype: str
    shape: str
    outputs: int
    terms: int
    cycles: int
    ms: float
    source: str          # "measured": fitted to measurements of this op and dtype; "estimate": anything else


@dataclass(frozen=True)
class Report:
    device: str
    title: str
    rows: tuple[Row, ...]
    cycles: int
    ms: float
    arena_bytes: int
    state_bytes: int
    extra_ram: int
    ram_bytes: int           # what arena, state and extra_ram need together
    ram_limit: int
    file_bytes: int
    file_limit: int
    fits: bool
    reasons: tuple[str, ...]  # why it does not fit
    label: str               # "measured" if every row is, else "estimate"
    note: str                # how good the fit is, and on what it was measured

    def __str__(self) -> str:
        lines = [f"{self.title}", f"{'#':>3} {'operation':<10} {'dtype':<5} {'shape':<34} {'outputs':>8} "
                 f"{'terms':>9} {'cycles':>11} {'ms':>9}  source"]
        lines += [f"{r.index:>3} {r.op:<10} {r.dtype:<5} {r.shape:<34} {r.outputs:>8,} {r.terms:>9,} "
                  f"{r.cycles:>11,} {r.ms:>9.2f}  {r.source}" for r in self.rows]
        lines += [f"one run: {self.cycles:,} cycles = {self.ms:,.2f} ms ({self.label})",
                  f"RAM:     {self.ram_bytes:,} of {self.ram_limit:,} bytes (arena {self.arena_bytes:,} + state "
                  f"{self.state_bytes:,} + extra {self.extra_ram:,})",
                  f"file:    {self.file_bytes:,} of {self.file_limit:,} bytes",
                  f"fits:    {'yes' if self.fits else 'no: ' + '; '.join(self.reasons)}", self.note]
        return "\n".join(lines)


def _fit_of(table: dict, op: str, dtype: str) -> tuple[dict | None, str]:
    """The coefficients for an operation, and whether they were measured for exactly this case."""
    rows = [row for row in table.get("op", []) if row["op"] == op]
    for row in rows:
        if row["dtype"] == dtype:
            return row, "measured"
    return (rows[0] if rows else None), "estimate"


def _row(program: Program, index: int, op: Operation, table: dict) -> Row:
    outputs, terms, calls = features(program, op)
    name, dtype = Op(op.code).name, dtype_of(program, op)
    fit, source = _fit_of(table, name, dtype)
    cycles = 0
    if fit is not None:
        cycles = max(0, round(fit["a"] + fit["b"] * outputs + fit["c"] * terms + fit["d"] * calls))
    shape = " x ".join(str(list(program.tensors[i].shape)) for i in op.inputs[:2])
    shape += f" -> {list(program.tensors[op.output].shape)}"
    return Row(index, name, dtype, shape, outputs, terms, cycles, 1000 * cycles / table["clock_hz"], source)


def _note(table: dict, rows: tuple[Row, ...]) -> str:
    fits = [_fit_of(table, r.op, r.dtype)[0] for r in rows]
    fits = [f for f in fits if f is not None]
    mean = max((f["mean_error"] for f in fits), default=0.0)
    worst = max((f["max_error"] for f in fits), default=0.0)
    where = table["provenance"]
    return (f"Cycles: fit to measurements ({where['date']}, {where['machine']}). For the operations used here the "
            f"fit is off by {mean:.0%} on average at most, {worst:.0%} in the worst sample.")


def _file_limit(table: dict) -> int:
    """The largest model file: `file_bytes`, or on the calculator what one AppVar holds."""
    return table["file_bytes"] if "file_bytes" in table else table["appvar_bytes"]


def _problems(table: dict, ram: int, size: int) -> tuple[str, ...]:
    reasons = []
    if ram > table["ram_bytes"]:
        reasons.append(f"needs {ram:,} bytes of RAM, a program has {table['ram_bytes']:,}")
    if size > _file_limit(table):
        holds = "the largest model file is" if "file_bytes" in table else "one AppVar holds"
        reasons.append(f"the file has {size:,} bytes, {holds} {_file_limit(table):,}")
    return tuple(reasons)


def report(program: Program | bytes, device: str | Path = "ti84ce", extra_ram: int = 0) -> Report:
    """Memory and time of a program (or the bytes of a .wgl file) on a device.

    `extra_ram` is what the caller needs beside arena and state, for example the learn memory.
    """
    table = load(device)
    if extra_ram < 0:
        raise ValueError("extra_ram can't be negative")
    data = bytes(program) if isinstance(program, (bytes, bytearray)) else program.to_bytes()
    program = from_bytes(data)
    rows = tuple(_row(program, i, op, table) for i, op in enumerate(program.ops))
    cycles = sum(r.cycles for r in rows) + (table["run_overhead_cycles"] if rows else 0)
    ram = program.arena_size + program.state_size + extra_ram
    reasons = _problems(table, ram, len(data))
    label = "measured" if all(r.source == "measured" for r in rows) else "estimate"
    return Report(str(device), table["title"], rows, cycles, 1000 * cycles / table["clock_hz"], program.arena_size,
                  program.state_size, extra_ram, ram, table["ram_bytes"], len(data), _file_limit(table),
                  not reasons, reasons, label, _note(table, rows))
