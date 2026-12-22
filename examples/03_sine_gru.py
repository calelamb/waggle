"""Follow a wave: a GRU that is called once per time step and keeps its state in between.

    python examples/03_sine_gru.py [--quick]

The compiled program takes one number and answers with the next one. Reset it between waves.
"""
from __future__ import annotations

import numpy as np

import _common as common
import waggle as wg
from waggle import data, interp, nn
from waggle.export.compile import compile as compile_model
from waggle.export.graph import Program
from waggle.quant import calibrate, prepare


class Waves(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gru, self.head = nn.GRU(1, 12), nn.Linear(12, 1)

    def forward(self, x: wg.Tensor) -> wg.Tensor:
        states, _last = self.gru(x)
        return self.head(states)


def follow(program: Program, waves: np.ndarray) -> np.ndarray:
    """Every wave [steps, 1] through the step program, in real values."""
    machine = interp.Interpreter(program)
    scale = program.tensors[program.outputs[0]].scale
    found = []
    for wave in waves:
        machine.reset()                                   # a new wave starts with an empty state
        found.append([machine.run(value) * scale for value in wave])
    return np.array(found)


def main() -> None:
    args = common.arguments(__doc__.splitlines()[0]).parse_args()
    count, epochs, fine = (128, 6, 2) if args.quick else (400, 15, 4)

    wg.manual_seed(0)
    train, test = data.sines(count, 20), data.sines(50, 20, seed=1)
    x, y = test.arrays
    loader = data.DataLoader(train, 32, shuffle=True, seed=0)

    model = Waves()
    common.fit(model, loader, nn.functional.mse_loss, epochs, lr=2e-2)
    with wg.no_grad():
        in_float = float(((model(wg.Tensor(x)).data - y) ** 2).mean())

    small = prepare(model, weights="int8")
    common.fit(small, loader, nn.functional.mse_loss, fine, lr=2e-2)
    calibrate(small, loader).eval()
    program = compile_model(small, example=x[:1])

    in_whole = float(((follow(program, x) - y) ** 2).mean())
    same = common.compare_with_c(program, x)

    print(f"{len(x)} waves of {x.shape[1]} steps, never trained on")
    print(f"mean squared error, float:          {in_float:.4f}")
    print(f"mean squared error, whole numbers:  {in_whole:.4f}")
    print(f"mean squared error, repeating the last value:  {float(((x - y) ** 2).mean()):.4f}")
    print(f"state kept between calls: {program.state_size} bytes")
    common.report_agreement(same)
    common.save(program, args.out, "sine_gru.wgl")
    print(f"measured on {common.machine()}")


if __name__ == "__main__":
    main()
