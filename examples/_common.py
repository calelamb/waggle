"""What the examples share: arguments, training, and the comparison of Python with C."""
from __future__ import annotations

import argparse
import platform
import shutil
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np

from waggle import interp, nn, optim
from waggle.export import pack
from waggle.export.graph import Program


def arguments(text: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=text)
    parser.add_argument("--quick", action="store_true", help="less data and fewer epochs, for the tests")
    parser.add_argument("--out", type=Path, default=Path("."), help="folder for the .wgl file")
    return parser


def fit(model: nn.Module, loader: Iterable, loss: Callable, epochs: int, lr: float) -> nn.Module:
    optimizer = optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(epochs):
        for x, y in loader:
            value = loss(model(x), y)
            optimizer.zero_grad()
            value.backward()
            optimizer.step()
    return model.eval()


def compare_with_c(program: Program, sequences: Iterable) -> int | None:
    """Runs every call in Python and in C and counts the calls whose output bytes are the same.

    Each sequence starts with an empty state. Returns None without a C compiler; raises
    SystemExit on the first difference, because that would be a bug in Waggle.
    """
    if shutil.which("cc") is None:
        return None
    from waggle.runtime import host

    python, c = interp.Interpreter(program), host.Model(program.to_bytes())
    inp, out = program.tensors[program.inputs[0]], program.outputs[0]
    same = 0
    for sequence in sequences:
        python.reset()
        c.reset()
        for value in sequence:
            python.run(value)
            stored = interp.quantize_input(value, inp.dtype, inp.scale).reshape(inp.shape)
            c.run(pack(stored, inp.dtype))
            if c.output() != python.tensor_bytes(out):
                raise SystemExit(f"C and Python differ at call {same}")
            same += 1
    return same


def report_agreement(same: int | None) -> None:
    if same is None:
        print("C runtime: not checked, there is no C compiler here")
    else:
        print(f"C runtime: {same} calls, the same bytes as the Python interpreter")


def save(program: Program, folder: Path, name: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    program.save(path)
    print(f"saved {path}: {path.stat().st_size} bytes, needs {program.arena_size + program.state_size} bytes of RAM")


def machine() -> str:
    return f"{platform.system()} {platform.machine()}, Python {platform.python_version()}, numpy {np.__version__}"
