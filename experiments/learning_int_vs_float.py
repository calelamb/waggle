"""Cards W-004 and W-005 in LAB.md: does learning in whole numbers on the device keep up with float SGD?

The same head, the same start, the same features and the same order of examples. The only difference is the
arithmetic of the learning step:
  float     SGD in float64 on the dequantized integer features (the reference)
  int16     Waggle's rule: int16 master weights behind the int8 weights (DESIGN.md, section 11)
  int8      W-005's long shot: the same rule without masters, the int8 weights changed directly

    python experiments/learning_int_vs_float.py          # about 30 s
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / "examples")]

import waggle as wg  # noqa: E402
from waggle import data, interp, learn, nn  # noqa: E402
from waggle.export import DType, Learn, compile, pack, unpack  # noqa: E402
from waggle.export.checks import SUM_LIMIT, row_bounds  # noqa: E402
from waggle.export.learnblock import read_rows  # noqa: E402
from waggle.quant import calibrate, prepare  # noqa: E402
from waggle.tensor import Tensor  # noqa: E402

import _common as common  # noqa: E402

HAND = __import__("04_learning_on_device")


def no_masters(block: bytearray, layer, r, x: np.ndarray, g: np.ndarray) -> int:
    """W-005: the int8 weights take the rounded step directly (the step is 256 times smaller than a master step)."""
    w, m, b = read_rows(bytes(block), layer)
    new_w = np.clip(w - learn.round_shift(np.outer(g, x) * r.w_mult, r.w_shift + 8), -127, 127)
    new_b = np.clip(b - learn.round_shift(g * r.b_mult, r.b_shift), -learn.BIAS_LIMIT, learn.BIAS_LIMIT)
    fits = row_bounds(new_w, new_b) <= SUM_LIMIT
    count = layer.out * layer.n
    block[layer.w_at:layer.w_at + count] = pack(np.where(fits[:, None], new_w, w), DType.I8)
    block[layer.m_at:layer.m_at + 2 * count] = pack(np.where(fits[:, None], new_w * 256, m), DType.I16)
    block[layer.b_at:layer.b_at + 3 * layer.out] = pack(np.where(fits, new_b, b), DType.I24)
    return int((~fits).sum())


def program_for(seed: int, lr: float):
    wg.manual_seed(seed)
    train = data.digits(2000, seed=seed)
    loader = data.DataLoader(train, 32, shuffle=True, seed=seed)
    model = nn.Sequential(nn.Linear(35, 64), nn.ReLU(), nn.Linear(64, 10))
    common.fit(model, loader, nn.functional.cross_entropy, 6, 1e-2)
    small = calibrate(prepare(model, weights="int8"), loader).eval()
    return compile(small, Tensor(train.arrays[0][:1]), learn=Learn(["2"], lr=lr))


def integer_accuracy(program, stream, test, epochs: int, rule) -> float:
    original = learn._update
    learn._update = rule
    try:
        twin = interp.Interpreter(program)
        twin.learn_start()
        for _ in range(epochs):
            for x, y in zip(*stream):
                twin.run(x)
                twin.learn(int(y))
        return HAND.accuracy(program, twin.learn_block(), *test)
    finally:
        learn._update = original


def float_accuracy(program, stream, test, epochs: int, lr: float) -> float:
    """Float SGD on the head, from its integer weights, on the integer program's own features."""
    op = program.ops[program.learn[0].op]
    x_t, w_t, b_t = (program.tensors[i] for i in op.inputs)

    def weights(t):
        return unpack(program.weights[t.offset:t.offset + t.nbytes], t.dtype, t.shape).astype(np.float64)

    w, b = weights(w_t) * w_t.scale, weights(b_t) * x_t.scale * w_t.scale

    def features(xs):
        machine = interp.Interpreter(program)
        return np.array([(machine.run(x), machine.read(op.inputs[0]))[1] for x in xs], dtype=np.float64) * x_t.scale

    train_f, test_f = features(stream[0]), features(test[0])
    for _ in range(epochs):
        for f, y in zip(train_f, stream[1]):
            z = w @ f + b
            p = np.exp(z - z.max())
            p /= p.sum()
            p[int(y)] -= 1
            w, b = w - lr * np.outer(p, f), b - lr * p
    return float(np.mean((test_f @ w.T + b).argmax(1) == test[1]))


def main() -> None:
    print("seed  lr      passes  before  float   int16   int8 (no masters)")
    gaps = []
    for seed in (0, 1):
        for lr in (0.002, 0.005, 0.01, 0.02, 0.05):
            program = program_for(seed, lr)
            stream, test = HAND.handwritten(200, seed=100 + seed), HAND.handwritten(500, seed=200 + seed)
            before = HAND.accuracy(program, None, *test)
            for epochs in (1, 3, 10):
                found = (float_accuracy(program, stream, test, epochs, lr),
                         integer_accuracy(program, stream, test, epochs, learn._update),
                         integer_accuracy(program, stream, test, epochs, no_masters))
                gaps.append((found[0] - found[1], found[1] - found[2]))
                print(f"{seed:4d}  {lr:<6}  {epochs:6d}  {before:.3f}   " + "   ".join(f"{a:.3f}" for a in found),
                      flush=True)
    worst = max(gaps)
    print(f"{len(gaps)} settings. int16 behind float by at most {max(g[0] for g in gaps):.3f}; "
          f"ahead of it by up to {-min(g[0] for g in gaps):.3f}. int8 behind int16 by up to {max(g[1] for g in gaps):.3f}")
    print(f"measured on {common.machine()}")


if __name__ == "__main__":
    main()
