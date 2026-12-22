"""How much of a learning step multiplies by zero (LAB.md, W-024).

The update of a weight is g[o]·x[i], rounded; when either is 0 nothing changes. This counts, on the Python
twin over every step of example 04 with both layers learning, the products with g = 0 or x = 0 and the rows
with g = 0. No eZ80 needed.

    PYTHONPATH=. python experiments/zero_products.py
"""
from __future__ import annotations

import numpy as np

import waggle.learn as learn
from ez80_learning_and_open import EXAMPLE, example_04
from waggle import interp

counts: dict[int, np.ndarray] = {}    # layer width -> [products, zero products, rows, zero rows, zero x]


def counting(original):
    def update(block, layer, r, x, g):
        c = counts.setdefault(layer.out * 1000 + layer.n, np.zeros(5, dtype=np.int64))
        zero = (g[:, None] == 0) | (x[None, :] == 0)
        c += [zero.size, int(zero.sum()), len(g), int((g == 0).sum()), int((x == 0).sum())]
        return original(block, layer, r, x, g)
    return update


def main() -> None:
    program, stream = example_04()
    model = program(["0", "2"])
    learn._update = counting(learn._update)
    twin = interp.Interpreter(model)
    twin.learn_start()
    steps = 0
    for x, label in [pair for _ in range(EXAMPLE["PASSES"]) for pair in zip(*stream)]:
        twin.run(x)
        twin.learn(int(label))
        steps += 1
    total = np.zeros(5, dtype=np.int64)
    print(f"{steps} steps of example 04, both layers learning")
    for key, (p, zp, rows, zr, zx) in sorted(counts.items()):
        out, n = divmod(key, 1000)
        total += (p, zp, rows, zr, zx)
        print(f"  layer {n} -> {out}: {zp / p:6.1%} of products are 0; rows with g = 0: {zr / rows:6.1%}; "
              f"inputs that are 0: {zx / (steps * n):6.1%}")
    print(f"  both: {total[1] / total[0]:.1%} of {total[0]:,} products are 0")


if __name__ == "__main__":
    main()
