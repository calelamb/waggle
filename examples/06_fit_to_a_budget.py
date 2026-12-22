"""Which digits model is best for the TI-84 Plus CE, in the time the hand-picked one takes?

    python examples/06_fit_to_a_budget.py [--quick] [--file-limit N]

Example 01's model (int4, 35 -> 24 -> 10) was picked by hand. Here waggle.fit tries 21 models, that one among
them, gives each the time it takes on the calculator, and prints accuracy, time, memory and size for all.
The data and the training recipe are those of example 01.
"""
from __future__ import annotations

import time

import _common as common
import waggle as wg
from waggle import data, device, fit, nn
from waggle.export.compile import compile as compile_model
from waggle.quant import calibrate, prepare

HAND = {"hidden": (24,), "weights": "int4"}  # what example 01 does
HELD_OUT = 3000                               # digits that measure the winner but never choose it
HIDDEN = [(8,), (16,), (24,), (32,), (48,), (16, 16), (32, 16)]
WEIGHTS = ["int8", "int4", "ternary"]


def build(config: dict) -> nn.Module:
    widths = (35, *config["hidden"])
    layers = [layer for a, b in zip(widths, widths[1:]) for layer in (nn.Linear(a, b), nn.ReLU())]
    return nn.Sequential(*layers, nn.Linear(widths[-1], 10))


def milliseconds_of(config: dict, loader: data.DataLoader, example: object) -> float:
    """The time of one run of a model. It follows from the shapes, so no training is needed."""
    small = prepare(build(config), weights=config["weights"])
    calibrate(small, loader, batches=1).eval()
    return device.report(compile_model(small, example=example, argmax=True), "ti84ce").ms


def compare(result: fit.Result) -> None:
    hand = next(r for r in result.rows if r.config == HAND)
    best = result.best
    print("\nfront:")
    for r in result.front:
        print(f"  {fit_name(r)}: {r.accuracy:.3f}, {r.ms:.2f} ms, {r.file:,} bytes")
    print(f"\nhand-picked {fit_name(hand)}: {hand.accuracy:.3f}, {hand.ms:.2f} ms, {hand.file:,} bytes, "
          f"{hand.ram:,} of RAM")
    if best is None:
        print("best: nothing fits the budget")
        return
    print(f"best        {fit_name(best)}: {best.accuracy:.3f}, {best.ms:.2f} ms, {best.file:,} bytes, "
          f"{best.ram:,} of RAM")
    print(f"the best is {100 * (best.accuracy - hand.accuracy):+.1f} points against the hand-picked model on the "
          f"test digits that chose it, {100 * (best.holdout - hand.holdout):+.1f} on {HELD_OUT:,} held-out digits "
          f"({hand.holdout:.3f} -> {best.holdout:.3f})")


def fit_name(r: fit.Row) -> str:
    return f"{r.config['hidden']} {r.config['weights']}"


def main() -> None:
    parser = common.arguments(__doc__.splitlines()[0])
    parser.add_argument("--file-limit", type=int, default=None, metavar="N", help="largest .wgl file in bytes")
    args = parser.parse_args()
    count, epochs, fine = (600, 3, 2) if args.quick else (2000, 6, 4)

    wg.manual_seed(0)
    train, test = data.digits(count), data.digits(300, seed=1)
    x, y = test.arrays
    held = data.digits(300 if args.quick else HELD_OUT, seed=2).arrays
    loader = data.DataLoader(train, 32, shuffle=True, seed=0)
    limit = milliseconds_of(HAND, data.DataLoader(train, 32), x[:1])
    budget = fit.Budget(ms=limit, file=args.file_limit)

    started = time.perf_counter()
    result = fit.search(build, fit.grid(hidden=HIDDEN, weights=WEIGHTS), train=loader, test=(x, y),
                        example=x[:1], device="ti84ce", budget=budget, epochs=epochs, fine=fine, seed=0,
                        holdout=held)
    elapsed = time.perf_counter() - started
    print(f"test digits: {len(x)}, never trained on. Time budget: {limit:.2f} ms, what the hand-picked model takes.")
    print(result)
    compare(result)

    if result.best is not None:
        program = result.best.program
        common.report_agreement(common.compare_with_c(program, ([row] for row in x)))
        common.save(program, args.out, "best.wgl")
    table = device.load("ti84ce")["provenance"]
    print(f"cost table: ti84ce.toml of {table['date']}, flags {table['flags']}")
    print(f"searched in {elapsed:.0f} s on {common.machine()}")


if __name__ == "__main__":
    main()
