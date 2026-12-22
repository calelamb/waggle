"""Does a learning setting chosen by fit.learning on one stream keep its word on another? (LAB.md, W-031, W-032)

Three ways to choose, on the same 9 settings: one stream (the bound, 3 points), one stream with half the bound,
and the worst of 4 streams (the samples and 3 resamples of them). Each choice is then learned from a second
stream of new samples of the same hand, and kept its word if printed held-out lost at most 3 points and the
hand gained 15 or more.

    PYTHONPATH=. python experiments/learning_transfer.py
"""
from __future__ import annotations

from guard_per_pass import E
from last_layer_only import small_model
from waggle import data, fit, interp

SEEDS = tuple((m, 100 * m + 1, 100 * m + 2, 100 * m + 3, 100 * m + 4) for m in range(8))
WAYS = {"one stream": dict(most_forgotten=0.03), "half bound": dict(most_forgotten=0.015),
        "worst of 4": dict(most_forgotten=0.03, streams=4)}


def after(program, stream, passes: int) -> bytes:
    twin = interp.Interpreter(program)
    twin.learn_start()
    for _ in range(passes):
        for x, label in zip(*stream):
            twin.run(x)
            twin.learn(int(label))
    return twin.learn_block()


def run(seeds: tuple[int, ...]) -> dict[str, bool]:
    model_seed, mine_seed, test_seed, printed_seed, rehearsed_seed = seeds
    small, example = small_model(model_seed)
    kept = data.digits(100, seed=rehearsed_seed).arrays
    tests = dict(new_test=E.handwritten(500, seed=test_seed), keep_test=data.digits(300, seed=printed_seed).arrays)
    second = E.handwritten(200, seed=mine_seed + 7)
    kept_word = {}
    for way, options in WAYS.items():
        chosen = fit.learning(small, example, layers=["0", "2"], new=E.handwritten(200, seed=mine_seed),
                              rehearse=kept, rates=(0.05, 0.02, 0.01), mixes=((1, 2), (1, 1), (2, 1)),
                              passes=E.PASSES, seed=model_seed, **tests, **options).best
        if chosen is None:
            print(f"model seed {model_seed} {way}: nothing kept its word on the first stream")
            kept_word[way] = False
            continue
        block = after(chosen.program, fit.mix(second, kept, *chosen.mix), E.PASSES)
        hand = E.accuracy(chosen.program, block, *tests["new_test"]) - chosen.new_before
        printed = E.accuracy(chosen.program, block, *tests["keep_test"]) - chosen.keep_before
        kept_word[way] = printed >= -0.03 and hand >= 0.15
        print(f"model seed {model_seed} {way}: rate {chosen.rate}, mix {chosen.mix[0]}:{chosen.mix[1]}; "
              f"second stream: hand {100 * hand:+.1f}, printed {100 * printed:+.1f} "
              f"{'keeps' if kept_word[way] else 'BREAKS'}", flush=True)
    return kept_word


if __name__ == "__main__":
    results = [run(s) for s in SEEDS]
    for way in WAYS:
        print(f"{way}: {sum(r[way] for r in results)} of {len(results)} kept their word on the second stream")
    print(f"measured on {E.common.machine()}")
