"""On-device learning settings chosen on the laptop (LAB.md, W-029): printed rehearsal share x rate, on the
twin, two seeds. A setting passes if printed held-out stays within 3 points and your hand gains 15 or more.

    PYTHONPATH=. python experiments/learning_settings.py
"""
from __future__ import annotations

import numpy as np

from guard_per_pass import E
from last_layer_only import small_model
from waggle import data
from waggle.export import Learn, compile

SHARES = ((1, 2), (1, 1), (2, 1))    # printed digits per your digits
RATES = (0.05, 0.02, 0.01)


def mixed(mine: tuple, kept: tuple, printed: int, yours: int) -> tuple[np.ndarray, np.ndarray]:
    """Your digits in order, with `printed` kept digits after every `yours` of them."""
    xs, ys, k = [], [], 0
    for i, (x, y) in enumerate(zip(*mine)):
        xs.append(x)
        ys.append(y)
        if (i + 1) % yours == 0:
            for _ in range(printed):
                xs.append(kept[0][k % len(kept[1])])
                ys.append(kept[1][k % len(kept[1])])
                k += 1
    return np.array(xs), np.array(ys)


def run(name: str, seeds: tuple[int, ...]) -> dict:
    model_seed, mine_seed, test_seed, printed_seed, rehearsed_seed, _ = seeds
    small, example = small_model(model_seed)
    mine, mine_test = E.handwritten(200, seed=mine_seed), E.handwritten(500, seed=test_seed)
    printed, kept = data.digits(300, seed=printed_seed).arrays, data.digits(100, seed=rehearsed_seed).arrays
    passed = {}
    for rate in RATES:
        program = compile(small, example, learn=Learn(["0", "2"], lr=rate))
        hand0, print0 = E.accuracy(program, None, *mine_test), E.accuracy(program, None, *printed)
        for share in SHARES:
            block = E.learn_on_device(program, mixed(mine, kept, *share))[0]
            hand, print_ = E.accuracy(program, block, *mine_test) - hand0, E.accuracy(program, block, *printed) - print0
            ok = print_ >= -0.03 and hand >= 0.15
            passed[(rate, share)] = ok
            print(f"{name} rate {rate:.2f}, {share[0]} printed per {share[1]} yours: hand {100 * hand:+5.1f}, "
                  f"printed {100 * print_:+5.1f} {'PASS' if ok else ''}", flush=True)
    return passed


if __name__ == "__main__":
    a = run("seed 0", (0, 1, 2, 3, 4, 5))
    b = run("seed 1", (1, 101, 201, 301, 401, 501))
    both = [k for k in a if a[k] and b[k]]
    print(f"settings that pass on both seeds: {both or 'none'}")
    print(f"measured on {E.common.machine()}")
