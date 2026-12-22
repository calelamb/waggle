"""Read small digits: train in float, round to int4 or int8, fine-tune, compile, compare with C.

    python examples/01_digits.py [--weights int8] [--quick]

The digits are 5 by 7 bitmaps, moved by a pixel and with 3% of the pixels flipped (waggle.data.digits).
"""
from __future__ import annotations

import numpy as np

import _common as common
import waggle as wg
from waggle import data, interp, nn
from waggle.export.compile import compile as compile_model
from waggle.quant import calibrate, prepare


def accuracy_float(model: nn.Module, x: np.ndarray, y: np.ndarray) -> float:
    with wg.no_grad():
        return float((model(wg.Tensor(x)).data.argmax(1) == y).mean())


def main() -> None:
    parser = common.arguments(__doc__.splitlines()[0])
    parser.add_argument("--weights", choices=("int4", "int8"), default="int4")
    args = parser.parse_args()
    count, epochs, fine = (600, 3, 2) if args.quick else (2000, 6, 4)

    wg.manual_seed(0)
    train, test = data.digits(count), data.digits(300, seed=1)
    x, y = test.arrays
    loader = data.DataLoader(train, 32, shuffle=True, seed=0)

    model = nn.Sequential(nn.Linear(35, 24), nn.ReLU(), nn.Linear(24, 10))
    common.fit(model, loader, nn.functional.cross_entropy, epochs, lr=1e-2)
    in_float = accuracy_float(model, x, y)

    small = prepare(model, weights=args.weights)
    common.fit(small, loader, nn.functional.cross_entropy, fine, lr=1e-2)
    calibrate(small, loader).eval()
    program = compile_model(small, example=x[:1], argmax=True)

    machine = interp.Interpreter(program)
    predicted = np.array([machine.run(row)[0] for row in x])
    same = common.compare_with_c(program, ([row] for row in x))

    print(f"test digits: {len(x)}, never trained on (guessing gets 0.100)")
    print(f"accuracy in float:           {in_float:.3f}")
    print(f"accuracy in whole numbers:   {float((predicted == y).mean()):.3f}  ({args.weights} weights)")
    common.report_agreement(same)
    common.save(program, args.out, "digits.wgl")
    print(f"measured on {common.machine()}")


if __name__ == "__main__":
    main()
