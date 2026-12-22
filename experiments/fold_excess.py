"""Do fold streams forget more than a real stream (LAB.md, W-035), and what predicts the hand (W-039)?

For every row of the folds run (seeds 0 to 7), the print loss on the stream as given and on the 3 folds; for
each seed's picked row, also on a second stream of new samples.

    PYTHONPATH=. python experiments/fold_excess.py
"""
from __future__ import annotations

import numpy as np

from guard_per_pass import E
from last_layer_only import small_model
from learning_transfer import GRID, SEEDS, WAYS, after
from waggle import data, fit


def run(seeds: tuple[int, ...]) -> tuple[list[float], list[float], list[float], list[float]]:
    model_seed, mine_seed, test_seed, printed_seed, rehearsed_seed = seeds
    small, example = small_model(model_seed)
    kept = data.digits(100, seed=rehearsed_seed).arrays
    tests = dict(new_test=E.handwritten(500, seed=test_seed), keep_test=data.digits(2000, seed=printed_seed).arrays)
    result = fit.learning(small, example, layers=["0", "2"], new=E.handwritten(200, seed=mine_seed), rehearse=kept,
                          seed=model_seed, **tests, **{**GRID, **WAYS["folds"]})
    excess = [float(np.mean(r.losses[1:]) - r.losses[0]) for r in result.rows]
    fresh, hand_fresh = [], []
    hand_folds = [g - r.gains[0] for r in result.rows for g in r.gains[1:]]
    for r in result.rows:     # every row, so the second stream is not only measured where the rule picked
        block = after(r.program, fit.mix(E.handwritten(200, seed=mine_seed + 7), kept, *r.mix), r.passes)
        printed = E.accuracy(r.program, block, *tests["keep_test"])
        fresh.append(float((r.keep_before - printed) - r.losses[0]))
        hand = E.accuracy(r.program, block, *tests["new_test"])
        hand_fresh.append(float((hand - r.new_before) - r.gains[0]))
    print(f"model seed {model_seed}: folds minus given {100 * np.mean(excess):+.2f} points "
          f"(sd {100 * np.std(excess):.2f}); new stream minus given {100 * np.mean(fresh):+.2f} "
          f"(sd {100 * np.std(fresh):.2f}) over {len(excess)} rows", flush=True)
    print(f"model seed {model_seed}: hand, new stream minus given {100 * np.mean(hand_fresh):+.2f} "
          f"(sd {100 * np.std(hand_fresh):.2f}); folds minus given {100 * np.mean(hand_folds):+.2f} "
          f"(centred sd {100 * np.std(hand_folds):.2f})", flush=True)
    return excess, fresh, hand_fresh, hand_folds


if __name__ == "__main__":
    pairs = [run(s) for s in SEEDS]
    excess = [x for e, *_ in pairs for x in e]
    fresh = [x for _, f, *_ in pairs for x in f]
    hand_fresh = [x for *_, h, _ in pairs for x in h]
    hand_folds = [x for *_, h in pairs for x in h]
    print(f"all, hand: new stream minus given {100 * np.mean(hand_fresh):+.2f} (sd {100 * np.std(hand_fresh):.2f}); "
          f"folds minus given {100 * np.mean(hand_folds):+.2f} (centred sd {100 * np.std(hand_folds):.2f})")
    print(f"all: folds minus given {100 * np.mean(excess):+.2f} points, new stream minus given "
          f"{100 * np.mean(fresh):+.2f} (sd {100 * np.std(fresh):.2f}), {len(excess)} rows")
    print(f"measured on {E.common.machine()}")
