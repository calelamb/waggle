"""A guard with stated slack (LAB.md, W-019), simulated on the twin before any C is written.

Example 04's stream, learned pass by pass as in guard_per_pass.py. After each pass the guard set (100 printed
digits that are never trained on) is scored; the pass is kept if it got at most `s` fewer right than before the
pass, else the learn memory is put back. Prints, per seed and slack: passes accepted, your hand, held-out printed.

    PYTHONPATH=. python experiments/guard_slack.py
"""
from __future__ import annotations

from guard_per_pass import E, trained
from waggle import data, interp

SLACKS = (0, 1, 2, 3, 5, 8, 12)


def right(program, block: bytes, xs, ys) -> int:
    return round(E.accuracy(program, block, xs, ys) * len(ys))


def with_slack(program, stream: tuple, guard: tuple, slack: int) -> tuple[bytes, int]:
    twin = interp.Interpreter(program)
    twin.learn_start()
    accepted = 0
    for _ in range(E.PASSES):
        saved = twin.learn_block()
        before = right(program, saved, *guard)
        for x, label in zip(*stream):
            twin.run(x)
            twin.learn(int(label))
        if right(program, twin.learn_block(), *guard) >= before - slack:
            accepted += 1
        else:
            twin.learn_resume(saved)
    return twin.learn_block(), accepted


def run(name: str, seeds: tuple[int, ...]) -> None:
    model_seed, mine_seed, test_seed, printed_seed, rehearsed_seed, guard_seed = seeds
    program = trained(model_seed)
    mine, mine_test = E.handwritten(200, seed=mine_seed), E.handwritten(500, seed=test_seed)
    printed = data.digits(300, seed=printed_seed).arrays
    rehearsed, guard = data.digits(100, seed=rehearsed_seed).arrays, data.digits(100, seed=guard_seed).arrays
    stream = E.with_rehearsal(mine, rehearsed)
    print(f"{name} before: your hand {E.accuracy(program, None, *mine_test):.3f}, "
          f"printed held-out {E.accuracy(program, None, *printed):.3f}")
    for slack in SLACKS:
        block, accepted = with_slack(program, stream, guard, slack)
        print(f"{name} slack {slack:2d}: accepted {accepted} of {E.PASSES}; your hand "
              f"{E.accuracy(program, block, *mine_test):.3f}; printed held-out {E.accuracy(program, block, *printed):.3f}",
              flush=True)


if __name__ == "__main__":
    run("seed 0", (0, 1, 2, 3, 4, 5))
    run("seed 1", (1, 101, 201, 301, 401, 501))
    print(f"measured on {E.common.machine()}")
