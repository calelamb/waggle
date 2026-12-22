"""LAB W-014: for how many test digits is it proved that wrong pixels don't change the model's answer?

    python experiments/prove_digits_flips.py

The int8 digits model of examples/01_digits.py (35 -> 24 -> 10, same data and seeds), 300 test digits.
For each, every input that differs in at most 1 or 2 pixels is run, and the answer has to stay the one
the model gives for the digit itself (which need not be the right one).
"""
from __future__ import annotations

import platform
import time

import numpy as np

import waggle as wg
from waggle import data, interp, nn, optim, prove
from waggle.export.compile import compile as compile_model
from waggle.export.graph import Program
from waggle.quant import calibrate, prepare


def fit(model: nn.Module, loader: data.DataLoader, epochs: int) -> None:
    optimizer = optim.Adam(model.parameters(), lr=1e-2)
    model.train()
    for _ in range(epochs):
        for x, y in loader:
            loss = nn.functional.cross_entropy(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    model.eval()


def digits_model() -> Program:
    """Exactly what examples/01_digits.py --weights int8 does, without --quick."""
    wg.manual_seed(0)
    train, test = data.digits(2000), data.digits(300, seed=1)
    loader = data.DataLoader(train, 32, shuffle=True, seed=0)
    model = nn.Sequential(nn.Linear(35, 24), nn.ReLU(), nn.Linear(24, 10))
    fit(model, loader, 6)
    small = prepare(model, weights="int8")
    fit(small, loader, 4)
    calibrate(small, loader).eval()
    return compile_model(small, example=test.arrays[0][:1], argmax=True)


def main() -> None:
    program = digits_model()
    x, y = data.digits(300, seed=1).arrays
    t = program.tensors[program.inputs[0]]
    stored = interp.quantize_input(x, t.dtype, t.scale)
    low, high = (int(v) for v in interp.quantize_input(np.array([0.0, 1.0]), t.dtype, t.scale))
    answers = prove.evaluate(program, stored)[:, 0]
    print(f"model: {len(program.to_bytes())} bytes; pixel off = {low}, on = {high}")
    print(f"test accuracy (argmax, exact): {float((answers == y).mean()):.3f}")

    for flips in (1, 2):
        started = time.perf_counter()
        verdicts = [prove.prove(program, prove.Points.flips(row, flips, low, high), prove.Class(int(answer)))
                    for row, answer in zip(stored, answers)]
        proved = [v.status == "proved" for v in verdicts]
        right = [p and a == label for p, a, label in zip(proved, answers, y)]
        unknown = sum(v.status == "unknown" for v in verdicts)
        print(f"up to {flips} flipped pixel(s): proved to keep the answer for {sum(proved)} of 300 digits "
              f"({sum(proved) / 300:.1%}), of those {sum(right)} with the right answer; {unknown} unknown; "
              f"{sum(v.points for v in verdicts):,} inputs run in {time.perf_counter() - started:.1f} s")
    print(f"measured on {platform.system()} {platform.machine()}, Python {platform.python_version()}, "
          f"numpy {np.__version__}")


if __name__ == "__main__":
    main()
