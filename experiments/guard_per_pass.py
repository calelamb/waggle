"""W-018: a guard that judges whole passes, on a kept set that is never rehearsed.

    python experiments/guard_per_pass.py

Example 04's learning (both layers, lr 0.05, 3 passes over 200 digits of a new hand, one rehearsed printed digit
after every two of yours), with wgl_learn_guarded called once per pass: the whole pass is the batch. The guard set
is 100 printed digits drawn with another seed than the 100 that are rehearsed. Twin and C are compared after
every call. Prints, per seed: held-out printed accuracy, your hand, the guard set, and the passes accepted.
"""
from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "examples")]
_spec = importlib.util.spec_from_file_location("example04", ROOT / "examples" / "04_learning_on_device.py")
E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E)

import waggle as wg  # noqa: E402
from waggle import data, interp, nn  # noqa: E402
from waggle.export import Learn, compile, pack  # noqa: E402
from waggle.quant import calibrate, prepare  # noqa: E402
from waggle.tensor import Tensor  # noqa: E402

# The rate the cards up to W-028 were measured with; example 04 now uses 0.01 (W-029).
RATE_THEN = 0.05


def trained(seed: int):
    wg.manual_seed(seed)
    train = data.digits(2000, seed=seed)
    loader = data.DataLoader(train, 32, shuffle=True, seed=seed)
    model = nn.Sequential(nn.Linear(35, 64), nn.ReLU(), nn.Linear(64, 10))
    E.common.fit(model, loader, nn.functional.cross_entropy, 6, 1e-2)
    small = calibrate(prepare(model, weights="int8"), loader).eval()
    return compile(small, Tensor(train.arrays[0][:1]), learn=Learn(["0", "2"], lr=RATE_THEN))


def records(program, xs, ys) -> bytes:
    inp = program.tensors[program.inputs[0]]
    return b"".join(pack(interp.quantize_input(x, inp.dtype, inp.scale), inp.dtype) + bytes([int(y)])
                    for x, y in zip(xs, ys))


def guard_per_pass(program, stream: tuple, guard: tuple) -> tuple[bytes, int]:
    """Learns pass by pass; a pass is kept only if the guard set is not worse after it. Returns block, accepted."""
    twin = interp.Interpreter(program)
    twin.learn_start()
    c = None
    if shutil.which("cc"):
        from waggle.runtime import host
        c = host.Model(program.to_bytes())
        c.learn_start()
    accepted = 0
    for _ in range(E.PASSES):
        kept = twin.learn_guarded(*stream, *guard)
        accepted += kept
        if c is not None:
            same = c.learn_guarded(records(program, *stream), records(program, *guard), len(stream[1]),
                                   len(guard[1]))
            if (same, c.learn_block()) != (kept, twin.learn_block()):
                raise SystemExit("C and Python learned different bytes: a bug in Waggle")
    return twin.learn_block(), accepted


def run(name: str, seeds: tuple[int, ...]) -> None:
    model_seed, mine_seed, test_seed, printed_seed, rehearsed_seed, guard_seed = seeds
    program = trained(model_seed)
    mine, mine_test = E.handwritten(200, seed=mine_seed), E.handwritten(500, seed=test_seed)
    printed = data.digits(300, seed=printed_seed).arrays
    rehearsed, guard = data.digits(100, seed=rehearsed_seed).arrays, data.digits(100, seed=guard_seed).arrays
    stream = E.with_rehearsal(mine, rehearsed)
    plain = E.learn_on_device(program, stream)[0]
    guarded, accepted = guard_per_pass(program, stream, guard)
    for label, block in (("before", None), ("unguarded", plain), ("per pass", guarded)):
        print(f"{name} {label:9s} printed held-out {E.accuracy(program, block, *printed):.3f}  "
              f"your hand {E.accuracy(program, block, *mine_test):.3f}  "
              f"guard set {E.accuracy(program, block, *guard):.3f}")
    print(f"{name} accepted {accepted} of {E.PASSES} passes of {len(stream[1])} examples", flush=True)


if __name__ == "__main__":
    run("seed 0", (0, 1, 2, 3, 4, 5))
    run("seed 1", (1, 101, 201, 301, 401, 501))
    print(f"measured on {E.common.machine()}")
