"""Learning only the last layer against both layers (LAB.md, W-028), on the twin, two seeds.

    PYTHONPATH=. python experiments/last_layer_only.py
"""
from __future__ import annotations

import waggle as wg
from guard_per_pass import E
from waggle import data, nn
from waggle.export import Learn, compile
from waggle.quant import calibrate, prepare
from waggle.tensor import Tensor

# The rate the cards up to W-028 were measured with; example 04 now uses 0.01 (W-029).
RATE_THEN = 0.05


def small_model(seed: int):
    wg.manual_seed(seed)
    train = data.digits(2000, seed=seed)
    loader = data.DataLoader(train, 32, shuffle=True, seed=seed)
    model = nn.Sequential(nn.Linear(35, 64), nn.ReLU(), nn.Linear(64, 10))
    E.common.fit(model, loader, nn.functional.cross_entropy, 6, 1e-2)
    return calibrate(prepare(model, weights="int8"), loader).eval(), Tensor(train.arrays[0][:1])


def run(name: str, seeds: tuple[int, ...]) -> None:
    model_seed, mine_seed, test_seed, printed_seed, rehearsed_seed, _ = seeds
    small, example = small_model(model_seed)
    mine, mine_test = E.handwritten(200, seed=mine_seed), E.handwritten(500, seed=test_seed)
    printed = data.digits(300, seed=printed_seed).arrays
    stream = E.with_rehearsal(mine, data.digits(100, seed=rehearsed_seed).arrays)
    for title, layers in (("both layers", ["0", "2"]), ("last layer", ["2"])):
        program = compile(small, example, learn=Learn(layers, lr=RATE_THEN))
        block = E.learn_on_device(program, stream)[0]
        hand = (E.accuracy(program, None, *mine_test), E.accuracy(program, block, *mine_test))
        print_ = (E.accuracy(program, None, *printed), E.accuracy(program, block, *printed))
        print(f"{name} {title:11s}: your hand {hand[0]:.3f} -> {hand[1]:.3f} ({100 * (hand[1] - hand[0]):+.1f}); "
              f"printed held-out {print_[0]:.3f} -> {print_[1]:.3f} ({100 * (print_[1] - print_[0]):+.1f})", flush=True)


if __name__ == "__main__":
    run("seed 0", (0, 1, 2, 3, 4, 5))
    run("seed 1", (1, 101, 201, 301, 401, 501))
    print(f"measured on {E.common.machine()}")
