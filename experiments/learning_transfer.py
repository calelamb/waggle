"""Does a learning setting chosen by fit.learning on one stream keep its word on another? (LAB.md, W-031, W-032)

Three ways to choose, on the same 9 settings: one stream (the bound, 3 points), one stream with half the bound,
and the worst of 4 streams (the samples and 3 resamples of them). Each choice is then learned from a second
stream of new samples of the same hand, and kept its word if printed held-out lost at most 3 points and the
hand gained 15 or more.

    PYTHONPATH=. python experiments/learning_transfer.py            # W-032
    PYTHONPATH=. python experiments/learning_transfer.py 2000 "one stream"   # W-033: 2,000 printed test digits
    PYTHONPATH=. python experiments/learning_transfer.py 2000 folds          # W-034; pooled W-036; schedules W-037
    SEEDS=8-23 PYTHONPATH=. python experiments/learning_transfer.py 2000 accept   # W-038, fresh seeds
"""
from __future__ import annotations

import os
import sys
import time

from guard_per_pass import E
from last_layer_only import small_model
from waggle import data, fit, interp
from waggle.fit_learning import _rate_text as rate_text

FIRST, LAST = (int(a) for a in os.environ.get('SEEDS', '0-7').split('-'))
SEEDS = tuple((m, 100 * m + 1, 100 * m + 2, 100 * m + 3, 100 * m + 4) for m in range(FIRST, LAST + 1))
WAYS = {"one stream": dict(most_forgotten=0.03), "half bound": dict(most_forgotten=0.015),
        "worst of 4": dict(most_forgotten=0.03, streams=4),
        "folds": dict(most_forgotten=0.03, folds=3, bound="predict", rates=(0.05, 0.02, 0.01, 0.005, 0.002),
                      mixes=((1, 2), (1, 1)), passes=(3, 5)),
        "pooled": dict(most_forgotten=0.03, folds=3, bound="pooled", rates=(0.05, 0.02, 0.01, 0.005, 0.002),
                       mixes=((1, 2), (1, 1)), passes=(3, 5)),
        "schedules": dict(most_forgotten=0.03, folds=3, bound="pooled", mixes=((1, 2), (1, 1)), passes=(3, 5),
                          rates=(0.05, 0.02, 0.01, 0.005, 0.002, *(tuple(r / 2 ** i for i in range(5))
                                                                    for r in (0.04, 0.02, 0.01)))),
        "accept": dict(most_forgotten=0.03, least_gained=0.15, folds=3, bound="pooled",
                       rates=(0.05, 0.02, 0.01, 0.005, 0.002), mixes=((1, 2), (1, 1)), passes=(3, 5))}
GRID = dict(rates=(0.05, 0.02, 0.01), mixes=((1, 2), (1, 1), (2, 1)), passes=E.PASSES)


def after(program, stream, passes: int) -> bytes:
    """The learn memory after `passes` passes; `program` may be one program, or one per pass (a schedule)."""
    programs = list(program) if isinstance(program, (list, tuple)) else [program] * passes
    twin = interp.Interpreter(programs[0])
    twin.learn_start()
    for i in range(passes):
        if programs[i] is not twin.program:
            block, twin = twin.learn_block(), interp.Interpreter(programs[i])
            twin.learn_resume(block)
        for x, label in zip(*stream):
            twin.run(x)
            twin.learn(int(label))
    return twin.learn_block()


def run(seeds: tuple[int, ...], keep: int = 300, ways: tuple[str, ...] = tuple(WAYS)) -> dict:
    """Per way: None if nothing was picked, else (both targets met, print within 3 points, hand within 5
    points of its gain as given), all on the second stream."""
    model_seed, mine_seed, test_seed, printed_seed, rehearsed_seed = seeds
    small, example = small_model(model_seed)
    kept = data.digits(100, seed=rehearsed_seed).arrays
    tests = dict(new_test=E.handwritten(500, seed=test_seed), keep_test=data.digits(keep, seed=printed_seed).arrays)
    second = E.handwritten(200, seed=mine_seed + 7)
    kept_word = {}
    for way, options in ((w, WAYS[w]) for w in ways):
        start = time.perf_counter()
        chosen = fit.learning(small, example, layers=["0", "2"], new=E.handwritten(200, seed=mine_seed),
                              rehearse=kept, seed=model_seed, **tests, **{**GRID, **options}).best
        seconds = time.perf_counter() - start
        if chosen is None:
            print(f"model seed {model_seed} {way}: nothing kept its word on the first stream ({seconds:.0f} s)",
                  flush=True)
            kept_word[way] = None      # said no: no promise to keep
            continue
        block = after(chosen.programs, fit.mix(second, kept, *chosen.mix), chosen.passes)
        hand = E.accuracy(chosen.program, block, *tests["new_test"]) - chosen.new_before
        printed = E.accuracy(chosen.program, block, *tests["keep_test"]) - chosen.keep_before
        given = chosen.gains[0] if chosen.gains else chosen.new_after - chosen.new_before
        kept_word[way] = (printed >= -0.03 and hand >= 0.15, printed >= -0.03, hand >= given - 0.05)
        print(f"model seed {model_seed} {way}: rate {rate_text(chosen.rate)}, mix {chosen.mix[0]}:{chosen.mix[1]}, "
              f"{chosen.passes} passes, forgets at most {100 * chosen.forgets:.1f} ({seconds:.0f} s); "
              f"second stream: hand {100 * hand:+.1f}, printed {100 * printed:+.1f} "
              f"(as given {100 * given:+.1f}) {'keeps' if kept_word[way][0] else 'BREAKS'}", flush=True)
    return kept_word


if __name__ == "__main__":
    keep = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    ways = tuple(sys.argv[2:]) or tuple(WAYS)
    print(f"printed test digits: {keep}")
    results = [run(s, keep, ways) for s in SEEDS]
    for way in ways:
        picked = [r[way] for r in results if r[way] is not None]
        print(f"{way}: picked on {len(picked)} of {len(results)}; of those, {sum(p[0] for p in picked)} met both "
              f"targets on the second stream; print missed on {sum(not p[1] for p in picked)}; the hand more than "
              f"5 points under its gain as given on {sum(not p[2] for p in picked)}")
    print(f"measured on {E.common.machine()}")
