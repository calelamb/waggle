# Waggle lab notebook

Predictions are written **before** the test runs and never edited afterward. Results are added below them. Labels: *measured here* (we ran it), *reported elsewhere* (cite it), *believed*.

---

### W-001  Same bytes on a 24-bit machine                    status: confirmed
Claim:          Every file the runtime accepts gives the same output bytes on the emulated eZ80 (24-bit sums) as in the Python interpreter, over 2,000 random programs.
Why it might be true: after the load-time bound (DESIGN 10) no sum can pass 22 bits, and the rest is integer arithmetic with defined rounding.
Prediction:     Claude p=0.85 that it holds on the first full run after the bound is in. Most likely failure if not: a place where C promotes to `int` (24 bits on the eZ80) and the host's 32-bit `int` hides an overflow.
Cheapest test:  tests/test_ez80.py, random programs from tests/randprog.py, cemu-headless with a stub ROM. Mac, under an hour.
Kill criterion: one accepted file with different bytes that we can't trace to a fixable bug.
Result:         *measured here*, 22 Dec. Before the bound (stream B, portable C kernels, `-Oz -DWGL_SUM24`): 44,224 of 44,224 in-bound random programs equal; 935 of 5,776 out-of-bound programs gave different bytes on the 24-bit machine. After the bound (main at 2887667): `tests/test_ez80.py --programs 20000 --seed 777`: 20,000 of 20,000 accepted programs equal, 65 s.
Surprise:       how often an unbounded file really differs: 16% of out-of-bound random programs. The bound is not a formality on a 24-bit machine.
Next:           repeat with the assembly kernels (W-009) and with learning on the eZ80 (W-006).

### W-002  The bound refuses no real model                   status: confirmed
Claim:          With the worst-case bound (128 for every activation), the five example models still compile, and lose less than 1 point of accuracy (or 5% relative error for the GRU).
Why it might be true: typical rows have mean |w| far below 127, and the exporter can make int8 weights coarser where a row is too large.
Prediction:     Claude p=0.70.
Cheapest test:  the accuracy table in tests/test_compile.py, before and after.
Kill criterion: a model that must lose more than 1 point, or can't be compiled.
Result:         *measured here*: the accuracy table of tests/test_compile.py is identical to four decimals before and after the bound, for all five models and all five formats.
Surprise:       none: no row of these small models came near the limit.
Next:           a model with long rows (n ≥ 500) would test it for real.

### W-003  The C and Python learning steps agree             status: confirmed
Claim:          For 1,000 random learnable programs × 20 steps each, the learn block and the outputs are the same bytes in C and Python after every step.
Prediction:     Claude p=0.90 once the tests exist (p=0.5 that the first try passes).
Cheapest test:  tests/test_learn.py against runtime/host.py. Minutes.
Kill criterion: none: a disagreement is a bug to fix, not a refutation. Recorded to keep the score honest.
Result:         *measured here* (stream A): `tests/test_learn.py --programs 10000 --steps 20 --seed 100000`, 92 s: the same memory and learn block after every step; 1,804,060 row updates, 80,309 skipped, 3,813 programs hit the master clamp. Also 1,000 × 20 at seed 0 and at size 3.
Surprise:       none reported; the first full run passed after the builder's own fixes (not counted).
Next:           the same on the emulated eZ80 (W-006).

### W-004  Integer learning is close to float learning        status: confirmed
Claim:          Fine-tuning only the last layer on the device (int16 masters, batch 1, integer SGD) ends within 3 points of float SGD on the same head, same data order, on a held-out set.
Why it might be true: int16 masters give 256 steps per int8 weight step, so small updates are not lost; the gradient is quantized to 1/127, which is coarse but unbiased-ish near the decision boundary.
Prediction:     Claude p=0.55.
Cheapest test:  examples/04_learning_on_device.py: digits, a frozen feature layer, a new head trained from zero on a shifted font. Mac, an evening.
Kill criterion: more than 3 points worse on two seeds.
Result:         *measured here*, `experiments/learning_int_vs_float.py`: digits model 35-64-10, head learning from 200 examples of a new hand, 2 seeds × lr 0.02/0.05 × 1/3 passes. int16 masters vs float SGD on the same features, start and order: largest gap 1.2 points, float ahead in 3 of 8, integers ahead in 3. At lr 0.002-0.01 and 10 passes (scratch run): largest gap 1.6 points, integers ahead.
Surprise:       integers were never meaningfully behind; my 0.55 was too timid. The 1/127 gradient is not the weak link at this size.
Next:           the same comparison for two learning layers, where the handed-back gradient is quantized twice.

### W-005  Long shot: no master weights at all                status: refuted
Claim:          Updating the int8 weights directly (no int16 masters, the same rounding) learns within 3 points of int16 masters, so learn memory could shrink from 3 to 1 byte per weight.
Why it might be true: with batch 1 and a large enough rate, many updates are a whole step anyway.
Prediction:     Claude p=0.10. Deterministic rounding throws away every update smaller than half a step, which should stall learning near the end.
Cheapest test:  the same script as W-004 with the Python twin changed to shift 0. An hour.
Kill criterion: more than 3 points worse.
Result:         *measured here*: without masters, at lr 0.02-0.05 the gap to int16 was at most 2.8 points (it looked confirmed). At lr 0.002-0.01, 3 and 10 passes, int8 fell 4-15 points behind (seed 1, lr 0.005, 10 passes: 0.440 vs 0.596) and at lr 0.002 hardly learned at all.
Surprise:       the cliff is sharp and sits where a typical update is about half an int8 step: big rates round to whole steps and lose little, small rates round to zero. My 0.10 was right for the claim as written, but the shape says masterless learning is a question of rounding, not of memory.
Next:           W-010: stochastic rounding from a seeded generator, the same in C and Python, without masters.

### W-006  A learning step is cheap on the eZ80              status: refuted
Claim:          One `wgl_learn` for a 64→10 head costs less than 4 times one forward pass of that LINEAR on the emulated eZ80.
Why it might be true: forward is out·n multiply-adds; the update is out·n multiply, shift, clamp and a shift for W, plus the bound check (out·n adds). Roughly 3×.
Prediction:     Claude p=0.60.
Cheapest test:  cycle counts from the emulator harness. Minutes, once stream B exists.
Kill criterion: more than 4×.
Result:         Refuted, 42×. The last layer of example 04 learning alone: 10.04 M cycles (209 ms) a step, against 239 k (5.0 ms) for its forward pass. Both layers: 46.4 M cycles, 966 ms a step. The bytes matched the twin: 2,000 random programs × 10 steps and 500 guarded calls, 0 differences, and all 900 steps of example 04 (0.772 at the end, as on the laptop; 890 s on the emulated calculator). `experiments/ez80_learning_and_open.py`, `tests/test_ez80_learn.py`.
Surprise:       About 16,000 cycles per weight, against the ~3× of a multiply-add (~130 cycles with the assembly) that the card assumed. Believed, from the source and the compiled code, not measured apart: every weight is worked out twice (once to check the bound, once to write it), each time with 32-bit multiplies and shifts that the 24-bit chip does in software.
Next:           W-023.

### W-007  The load-time proof is cheap enough to leave on     status: refuted
Claim:          Checking the section 10 bound for 100 KB of int8 weights in `wgl_open` takes under 1 s on the emulated eZ80 at 48 MHz.
Why it might be true: one read, one absolute value and one 24-bit add per weight; ez80-clang -Oz should need about 30-60 cycles for that, so 3-6 M cycles, 0.06-0.12 s.
Prediction:     Claude p=0.85 under 1 s; p=0.55 under 0.15 s.
Cheapest test:  a LINEAR with 100 KB of weights through the stream B harness: cycles of wgl_open minus a model with the same CRC work and no weights. Minutes.
Kill criterion: over 1 s.
Result:         Refuted, both predictions. 100 KB of int8 weights: the proof alone takes 258.8 M cycles, 5.4 s; all of `wgl_open` 11.2 s. 1 KB: 2.59 M cycles of proof, 123 ms for the whole open. Ternary is worse, 100 KB opens in 33 s. Run again for the 100 KB int8 file: the same cycles to the last one (537,316,650 for the open, 258,807,477 for the proof). The emulator is deterministic, so this shows the tooling repeats, not that other weights cost the same.
Surprise:       About 2,500 cycles per int8 weight, against the card's 30 to 60: off by 40 to 80 times. The same 32-bit software arithmetic as in W-006 (believed). For a model of a few KB, as all the examples are, the open costs 0.1 to 1 s once at start; for a 100 KB model it is too slow to leave as it is.
Next:           W-023.

### W-008  The checksum, not the proof, is the slow part of opening a file     status: confirmed
Claim:          For the same 100 KB file, the CRC-32 in `wgl_open` costs more cycles than the sum bound.
Why it might be true: the CRC works on 32-bit values, which the eZ80 handles in software (its registers are 24-bit), two table steps per byte.
Prediction:     Claude p=0.70.
Cheapest test:  the same run as W-007, with the CRC and the bound timed apart.
Kill criterion: the bound costs more.
Result:         Confirmed as worded, for int8, barely: the CRC costs 1.08 to 1.18 times the proof from 1 KB to 100 KB (1 KB: 3.06 M against 2.59 M cycles; 50 KB: 139 M against 129 M). For packed weights the proof costs more: CRC/proof is 0.40 to 0.44 for int4 and 0.22 to 0.24 for ternary.
Surprise:       Both are slow, about 2,700 cycles per byte for the CRC. The question the card asked ("which half to make faster") has the answer "both".
Next:           W-023 for the proof; a CRC on 24-bit halves or a table of 16 is a separate card if W-023 works.

### W-009  Assembly dot products are an order of magnitude faster     status: refuted
Claim:          eZ80 assembly for `wgl_dot_i8` needs at most 60 cycles per multiply-add on the emulated eZ80 (the portable C build measured about 650, stream B, 22 Dec), and gives the same bytes on every random program.
Why it might be true: `mlt` multiplies 8 × 8 bits in hardware; a loop of two loads, a sign fix, a multiply and a 24-bit add is about 30-50 cycles. The C build calls a library routine for every product.
Prediction:     Claude p=0.60 for ≤ 60 cycles; p=0.80 for at least 10× faster than C; p=0.40 that int4 gets within 1.5× of int8 (unpacking nibbles costs).
Cheapest test:  the stream B harness with the assembly kernels linked in place of the C ones; single-LINEAR programs of several sizes. An afternoon.
Kill criterion: less than 5× faster.
Result:         Mixed; the headline claim is refuted (stream D, emulated revision M, weights in flash, single-LINEAR programs, cycles per multiply-add from the difference between 1024x16 and 256x32). Cycles per multiply-add, C against assembly: int8 with activations of both signs 663 -> 128 (5.2x); int8 with activations >= 0, 663 -> 116 (5.7x); int4 1,905 -> 147 (13x); ternary 2,019 -> 136 (15x). At most 60 cycles: refuted (116 to 128). At least 10x for int8: refuted; met for int4 and ternary. int4 within 1.5x of int8: confirmed (1.15x). Kill criterion (under 5x): not met per multiply-add (5.2x), but a whole 1024x16 int8 LINEAR goes from 11.01M to 2.21M cycles, 4.98x: borderline, and recorded as such. Same bytes: 17,790 of 17,790 bounded random programs equal to Python; asm build against C build on 20,000 programs including unbounded ones, 0 differ; 1,000,000 direct kernel cases per group against a Python model. Runtime code 27,267 -> 28,022 bytes.
Surprise:       `MLT` multiplies unsigned bytes, so a signed product needs branches: about 76 cycles when both numbers are positive and about 120 otherwise. Cost now depends on the signs of the data, which the cost model (linear in sizes) cannot see. And the slow part moved: depthwise 3x3 still costs about 3,600 cycles per multiply-add, spent in the C index arithmetic of `wgl_window_sum`, not in the products. Also found: the stream B harness read the timer while it counted, so a sample could be off by 65,536 cycles.
Next:           The narrow formats are now nearly as cheap per multiply-add as int8, which reopens W-016 (rerun the search). The next big win is the convolution window code in ops.c.

### W-010  Long shot: masterless learning with seeded stochastic rounding     status: proposed
Claim:          Without master weights, rounding each update up or down at random (xorshift seeded in the learn block, the same numbers in C and Python, so the twin stays exact) learns within 3 points of int16 masters at lr 0.005 with 10 passes, where deterministic rounding lost 12-16 points (W-005). Learn memory would drop from 3 to about 1 byte per weight.
Why it might be true: stochastic rounding is unbiased, so small updates survive on average; it is the standard fix in low-precision training (reported elsewhere: Gupta et al. 2015, NITI).
Prediction:     Claude p=0.45. Against it: batch 1 and int8 resolution give a lot of noise per step, and the bias is far from the only problem near the end of training.
Cheapest test:  a third rule in experiments/learning_int_vs_float.py. An hour. Only if it wins does it go into the runtime.
Kill criterion: more than 3 points behind int16 on either seed.
Result:
Surprise:
Next:

### W-011  Guarded learning keeps what it knew                  status: refuted
Claim:          In example 04 (both layers learning, lr 0.05, 3 passes over 200 digits of a new hand), guarded learning in batches of 20 with the 100 kept printed digits as the guard ends with printed accuracy (on 300 held-out printed digits) within 2 points of where it started, and with accuracy on the new hand within 5 points of unguarded learning with rehearsal (0.772 on seed 0).
Why it might be true: the guard refuses exactly the batches that hurt the kept set, and the kept set stands for the printed font.
Prediction:     Claude p=0.45. Against it: a guard on 100 examples overfits them; held-out printed digits can still drop, and refusing batches slows learning on the new hand.
Cheapest test:  example 04 with the guard, two seeds. Minutes, once the guard exists.
Kill criterion: held-out printed accuracy drops by more than 2 points, or the new hand ends more than 5 points below unguarded learning.
Result:         Refuted on both seeds (stream E, M3 Max, 2026-12-22). The guard refused 43 of 45 batches (seed 0) and 44 of 45 (seed 1). Your hand: 0.458 -> 0.436 guarded against 0.772 unguarded (seed 0); 0.420 -> 0.450 against 0.792 (seed 1), 34 points below the kill line. Held-out printed: 0.937 -> 0.860 guarded, 0.853 unguarded (seed 0); 0.943 -> 0.930 and 0.920 (seed 1). The kept set never got worse (0.910 and 0.940 throughout), as promised. Seed 1 changes the model, training data and hand (seeds 101, 201, 301, 401). Same bytes in C and Python over 5,000 random guarded calls.
Surprise:       Two. (1) Unguarded learning first costs the kept set and then wins it back (seed 0, after each batch of pass 1: 91, 88, 87, 86, 84, 88, 92 ... 94%). A guard that judges every batch on its own refuses the dip and so never reaches the recovery: the guard is too short-sighted, not too strict. (2) The kept set is a poor stand-in for the printed font: example 04 rehearses on those same 100 digits, so unguarded learning ends at 0.990 on them while held-out printed digits fall to 0.853. Even the guarded run lost 7.7 points of held-out printed on seed 0 with the kept score flat. A guard that is also trained on is grading its own homework.
Next:           The promise holds (it never lowers the kept score) but the policy it enables is useless as configured. Spawned W-018: judge once per pass, on a kept set that is not rehearsed.

### W-012  Proving over every input is cheap at this size       status: confirmed
Claim:          Checking one property over all 65,536 inputs of a two-input int8 model (2 -> 16 -> 16 -> 3) by batched exact evaluation takes under 2 s on the M3 Max.
Why it might be true: 65,536 rows times about 300 multiply-adds is 20 million integer operations; numpy does that in well under a second.
Prediction:     Claude p=0.85. Against it: per-operation Python overhead in the batched evaluator, and int64 temporaries.
Cheapest test:  `prove.prove(program, Box.all(program), Never(c))` on the thermostat of example 05, timed. Minutes.
Kill criterion: over 2 s.
Result:         Confirmed (example 05, M3 Max, Python 3.12.5, NumPy 2.5.5). A property over every one of the thermostat's 65,536 inputs (Box.all) was proved in 0.030 s, 65,567 runs including centres. A plain batched evaluation of all 65,536 inputs takes 0.022 s. 60 times under the 2 s bound.
Surprise:       Nothing; the margin was larger than expected. At this size exhaustive checking is cheaper than writing the test.
Next:           The question moves to inputs too many to enumerate: W-013 and the digits model.

### W-013  Bounds prune most of the box                          status: refuted
Claim:          On the thermostat of example 05, the search decides "never HEAT while the room is 20 or more steps too warm" (a box of 27,540 inputs) after running fewer than 10% of those inputs exactly (centres plus enumerated leaves).
Why it might be true: far from the decision boundary the interval bounds of a 3-layer model are tight enough to settle whole sub-boxes.
Prediction:     Claude p=0.50. Against it: interval bounds widen layer by layer (no correlations kept), and a box that touches the boundary must be split down to small pieces.
Cheapest test:  example 05, counting verdict.points. Minutes.
Kill criterion: 10% or more of the points run exactly.
Result:         Refuted, and the result depends on the rule. The final example 05 proves "never HEAT when e >= 20" after running 6,918 of 27,540 inputs (25.1%, 9 nodes, 0.005 s). With enumerate_below=64 it runs 782 (2.8%, 83 nodes, 0.023 s), which would pass. Before the proof that counts, two rounds found counterexamples ((20, -48) and (20, -119)), which were added to training; the certificate replays without the search.
Surprise:       Stream F's first, gentler thermostat rule gave a model the bounds proved alone, with 0 inputs run. The example's rule was then changed (look ahead e + r, with r clipped to ±30) so that the first model breaks the property, to show the repair loop. That choice was made after seeing a result, so this card is weak evidence either way: the share of inputs run swings from 0% to 25% with the rule and the leaf size. Read the default `enumerate_below=4096` as the knob that sets it.
Next:           A fair test needs rules fixed before training: several rules, each predicted, with enumerate_below stated.

### W-014  The digits model shrugs off one wrong pixel           status: refuted
Claim:          For at least 90% of the 300 test digits, it is proved that no single flipped pixel changes the int8 digits model's answer (35 -> 24 -> 10, example 01 trained as int8).
Why it might be true: training adds 3% pixel noise, about one flipped pixel per digit.
Prediction:     Claude p=0.60. Against it: near-tied digits (3/8, 1/7) flip on one pixel, and an int8 model has coarse margins. The 2-pixel figure is reported beside it with no prediction.
Cheapest test:  `waggle prove digits.wgl --around test.npy --flips 1`. Seconds.
Kill criterion: below 90%.
Result:         Refuted, far off (experiments/prove_digits_flips.py, M3 Max). Int8 digits model 35 -> 24 -> 10, test accuracy 0.903. Proved to keep its answer under any 1 flipped pixel: 88 of 300 test digits (29.3%), 87 of them answered correctly. Under any 2: 6 of 300 (2.0%). A brute force through the interpreter agrees: 88. Of all single-pixel flips, 12.5% change the answer.
Surprise:       The model is 90% accurate and fragile: for 7 digits in 10 there is at least one pixel whose flip changes the answer, although training adds 3% pixel noise (about one flip per digit). Accuracy on noisy test digits does not say this; only checking every neighbour does. This is the kind of fact the prover exists to find.
Next:           Train on the counterexamples (as example 05 does for the thermostat) and measure how far the share of 1-flip-safe digits rises, and what it costs in accuracy.

### W-015  The budget search beats the hand-picked model         status: confirmed
Claim:          On digits, `fit.search` over 12 or more candidates with a time budget equal to example 01's model on the TI-84 CE finds a candidate at least 2 points more accurate (exact, on the twin) than example 01's int4 35 -> 24 -> 10 on the same test set.
Why it might be true: example 01's shape was picked by hand, once; int8 weights cost less time per multiply-add on the eZ80 than int4, so the same time buys a wider int8 layer.
Prediction:     Claude p=0.55. Against it: the hand model is already near this dataset's ceiling (0.903 in float).
Cheapest test:  example 06. Minutes.
Kill criterion: no candidate in budget is 2 points better.
Result:         Confirmed on seed 0 (example 06, M3 Max, 13 s for 21 candidates, cost table ti84ce.toml of 2026-12-22, portable C kernels). Budget 55.41 ms. Best: int8 35 -> 48 -> 10, 0.943 against the hand-picked 0.897 on the 300 test digits (+4.7), and 0.936 against 0.904 on 3,000 held-out digits that chose nothing (+3.2), while 17% faster (45.92 ms) and 2.8 times the file (2,602 bytes). Over seeds 0 to 7 (stream G): +4.7, +1.7, +3.7, +4.0, +0.3, +0.3, +2.0, +5.0 on test, at least 2 points in 5 of 8; on fresh digits -0.7 to +3.5, mean +2.6. Six candidates were dropped untrained, over the time budget.
Surprise:       The table's best is chosen on the same 300 digits it reports, so its accuracy is optimistic by about a point and a half here (+4.7 on test against +3.2 held out). fit.search now takes holdout=, measured on the twin and never used to choose.
Next:           Rerun after the assembly kernels (W-009) change the cost table: the ranking of int8 against int4 is a property of the kernels, not of the model.

### W-016  Long shot: fewer bits pay off when time is the limit  status: refuted
Claim:          With a time budget and no file-size limit, an int4 or ternary candidate is on the Pareto front of the digits search on the TI-84 CE, with the cost table in force when the search runs.
Why it might be true: fewer bits allow more weights per byte read, and with assembly kernels (W-009) the cost per multiply-add may no longer favour int8.
Prediction:     Claude p=0.15. Against it: with the portable kernels an int4 multiply-add costs about 3 times an int8 one (ti84ce.toml), so int8 wins on time; fewer bits win on file size, which this budget doesn't limit.
Cheapest test:  example 06 with --no-file-limit. Minutes.
Kill criterion: only int8 candidates on the front.
Result:         Refuted as meant; confirmed as worded, which is my error. The front in DESIGN 15 has three axes (accuracy, ms, file), so int4 and ternary candidates are on it at seed 0 (6 of 10 front rows), but only because they are smaller files. On accuracy and time alone, no int4 or ternary candidate is undominated in any of seeds 0 to 7: at every width int8 was both faster and more accurate (for example 35 -> 16 -> 10: int8 0.913 in 20.78 ms, int4 0.853 in 39.75 ms, ternary 0.717 in 41.47 ms). Scored as refuted, because the question was whether fewer bits pay off when time is the limit.
Surprise:       With the portable kernels a ternary multiply-add is slower than an int8 one (measured), though it needs no multiply. Believed, not measured: unpacking 2-bit weights costs more than the eZ80's multiply saves.
Next:           Rerun after W-009's assembly kernels. Lesson for writing cards: name the axes of any front in the claim itself.

### W-017  A probe run on a laptop predicts the laptop            status: refuted
Claim:          A device table made by `waggle probe` on the host (M3 Max, clock_gettime, 30 samples per operation) predicts the time of one run of each of examples 01 to 03's models within 25% of the time measured with the probe's own timer.
Why it might be true: the cost model is linear in outputs, terms and calls, and the probe measures the same kernels.
Prediction:     Claude p=0.40. Against it: caches, branch prediction and frequency scaling on a laptop make small operations noisy, and the timer resolution is near the cost of a small operation.
Cheapest test:  `waggle probe make`, cc, run, `waggle probe read`, then time the three models with the same port. Minutes.
Kill criterion: any of the three off by more than 25%.
Result:         Refuted (experiments/probe_host.py, stream H; M3 Max, clang 17, -O2, ticks in ns, load average 8 to 14 from other work on the machine). Predicted against measured, error in runs 1/2/3: digits 1,613 against 1,625 ns (-1/-2/+3%); next letter 9,293 against 7,250 ns (+28/+27/+51%); sine GRU 1,829 against 1,916 ns (-5/-5/+64%). 750 of 750 samples gave the twin's bytes in each of the 3 runs: the host port is bit-exact.
Surprise:       Measured times are bimodal: over 30 launches next letter took either about 7,250 or about 10,000 ns, a ratio near 1.38, with nothing between. Believed, not measured: the M3 Max moves the process between performance and efficiency cores, so a table measured on one kind of core is used to predict runs on the other.
Next:           W-020 tests the core explanation with the efficiency cores only (macOS runs background-priority work on them alone).

### W-018  A guard that looks a whole pass ahead                status: refuted
Claim:          In example 04 with a kept set of 100 printed digits disjoint from the 100 used for rehearsal, a guard that saves the learn memory at the start of each pass and checks once at its end (3 decisions, not 45) accepts at least 2 of 3 passes, keeps held-out printed accuracy within 2 points of where it started, and ends within 5 points of unguarded learning on your hand.
Why it might be true: W-011 showed the kept score dips and recovers within a pass, so a decision at the end of the pass sees the recovery; a kept set that is never trained on measures forgetting rather than memorisation.
Prediction:     Claude p=0.25. Against it: held-out printed fell 7.7 points even when the rehearsed set held steady, so an unrehearsed guard may refuse every pass; and refusing a whole pass throws away a third of the learning.
Cheapest test:  the C API already does it: call wgl_learn_guarded once per pass with the whole pass as the batch. Example 04 with a --guard-pass flag, two seeds. Minutes.
Kill criterion: fewer than 2 of 3 passes accepted, or either accuracy outside its bound.
Result:         Refuted on both seeds (experiments/guard_per_pass.py, M3 Max, 3.5 s). 0 of 3 passes accepted on either seed, so nothing was learned: your hand stayed at 0.458 (seed 0) and 0.420 (seed 1). Unguarded on the same stream: your hand 0.772 and 0.792; the unrehearsed guard set 0.920 -> 0.820 and 0.960 -> 0.890; held-out printed 0.937 -> 0.853 and 0.943 -> 0.920. C and the twin gave the same bytes after every call.
Surprise:       The guard was right. On a set it is never trained on, the guard score falls as far as the held-out printed digits do (10 and 7 points), so it measures forgetting faithfully, and every pass forgets. W-011 and W-018 together say the problem is the learning rule (both layers at lr 0.05 overwrite the printed font), not the guard. A strict guard turns that into "learn nothing".
Next:           Make the trade-off a dial: a guard that accepts a pass if the kept score drops by at most a stated number of examples (a slack argument), so "learn my hand, lose at most 2 points of print" is a sentence the device can keep. Separately, lower the first layer's rate. Card W-019.

### W-019  A guard with stated slack learns and keeps its word  status: refuted
Claim:          With a slack argument added to the guard (accept a pass if the unrehearsed kept score drops by at most s examples) and s = 2 of 100, example 04's stream accepts at least 1 of 3 passes on both seeds, gains at least 15 points on your hand, and loses at most 3 points of held-out printed digits.
Why it might be true: the guard set tracks held-out printed within about 3 points (W-018); the first pass may cost less than later ones, because the hand is new and the font is still intact.
Prediction:     Claude p=0.20. Against it: W-018 shows unguarded passes cost 7 to 10 points, so a 2-point slack may refuse every pass; a lower rate on the first layer may be needed too.
Cheapest test:  a slack sweep in experiments/guard_per_pass.py, done in Python first (the twin), and in C only if it pays. An hour.
Kill criterion: no pass accepted at s = 2, or the printed loss over 3 points.
Result:         Refuted. Simulated on the twin (`experiments/guard_slack.py`, 8 s): with s = 2, 0 of 3 passes accepted on both seeds. Seed 0 accepts all 3 only from s = 8 (your hand 0.458 -> 0.772, printed held-out 0.937 -> 0.853); seed 1 accepts none even at s = 12. No C was written.
Surprise:       The forgetting comes early and then partly reverses. Guard set after 50, 100 and 200 examples of the first pass and after each pass: seed 0: 92 -> 89, 88, 86 | 85, 84, 82; seed 1: 96 -> 85, 87, 93 | 83, 87, 89 (printed held-out 0.943 -> 0.837, 0.900, 0.920). A guard that judges each pass against where it started refuses the first dip, and nothing later gets a chance. As in W-011, a greedy guard can't follow a path that gets worse before it gets better.
Next:           The learning rule, not the guard: W-028.

### W-020  The bimodal laptop times are two kinds of core       status: refuted
Claim:          Run under `taskpolicy -c background` (efficiency cores only on Apple silicon), the probe, the table it gives and the three model timings of W-017 are steady (over 30 launches of next letter, slowest/fastest under 1.15) and all three predictions fall within 25%.
Why it might be true: the two modes of W-017 differ by about 1.38, near the gap between the M3 Max's two kinds of core at the same work; on one kind of core the linear model has nothing to mix up.
Prediction:     Claude p=0.45. Against it: efficiency cores share caches and still change frequency; the other work on the machine (load 8 to 14) still competes; and the +28% of next letter could be a model error (attention ops), not noise.
Cheapest test:  experiments/probe_host.py with each binary run under taskpolicy -c background. Minutes.
Kill criterion: slowest/fastest of 1.15 or more, or any prediction off by more than 25%.
Result:         Refuted (experiments/probe_host.py --launcher "taskpolicy -c background" --launches 30; M3 Max, load average 5.0). Over 30 launches, slowest/fastest: digits 2.54, next letter 2.52, sine GRU 1.26. Predictions against the first timing: -58%, -18%, -50%. 750 of 750 samples bit-exact.
Surprise:       On the efficiency cores alone the spread got worse, not better, and it is still two clusters (digits: fastest 1,541, median 3,709 ns). So the kind of core is not the explanation. One timed run is 1 to 15 microseconds and the probe keeps the fewest ticks of 5, so a whole measurement lasts well under a millisecond. Believed, not measured: that is too short for the processor to leave a low clock, so each launch measures whatever clock it found.
Next:           W-021: many more repeats, so the processor has time to reach its clock before the fewest ticks are kept.

### W-021  A laptop needs a warm-up before it is measured        status: refuted
Claim:          With 2,000 repeats in place of 5 (the fewest ticks kept) and no launcher, over 30 launches of each model slowest/fastest is under 1.15 for all three, and all three predictions of a table probed the same way fall within 25%.
Why it might be true: 2,000 runs of even the smallest model last several milliseconds, enough for the clock to rise, and the minimum then picks a run at full speed.
Prediction:     Claude p=0.50. Against it: other work on the machine (load 5) can still slow a whole launch; the attention ops of next letter were 27% off even on its fast launches, which may be the cost model, not the clock.
Cheapest test:  experiments/probe_host.py --repeat 2000 --launches 30. Minutes.
Kill criterion: slowest/fastest of 1.15 or more for any model, or any prediction off by more than 25%.
Result:         Refuted (experiments/probe_host.py --repeat 2000 --launches 30; M3 Max, load average 4.4). Slowest/fastest over 30 launches: digits 2.17, next letter 1.02, sine GRU 1.07. Predictions: -75%, -28%, -76%. 750 of 750 samples bit-exact, but 186 of them measured 0 ticks.
Surprise:       The warm-up half worked: two of three models became steady, and twice as fast as any launch with 5 repeats (next letter 3,500 against 7,250 ns), which supports the clock explanation of W-017 and W-020 (still believed, not measured directly). But warm, a single small operation takes less than one tick of the Mac's timer (about 42 ns), so a quarter of the samples read 0 and the fitted table is far too cheap. The probe's "fewest ticks of single runs" fits a microcontroller with a cycle counter; it does not fit a fast computer with a coarse clock.
Next:           For fast machines, time a loop of runs and divide, and warm up first. docs/new-chip.md now says the probe is for chips with a fine timer. Not a priority: the targets are microcontrollers.

### W-022  With assembly kernels, fewer bits pay off in time      status: refuted
Claim:          Rerunning example 06 with the cost table of the assembly kernels (ti84ce.toml as measured on the merged runtime, 2026-12-22), at least one int4 or ternary candidate is undominated on accuracy and time alone (no other candidate that fits is at least as accurate and at least as fast, and better in one).
Why it might be true: per multiply-add int4 is now 147 cycles and ternary 136 against int8's 128 (W-009), so the time gap at equal width almost closes, and a narrow format could buy a wider layer.
Prediction:     Claude p=0.20. Against it: at equal width int8 is still a little faster and clearly more accurate (W-016: 0.913 against 0.853 and 0.717 at width 16), and these models are small enough that each operation's fixed cost (about 100,000 cycles) dominates, so width is cheap in int8 too.
Cheapest test:  example 06, then check the front on (accuracy, ms). A minute.
Kill criterion: every candidate undominated on (accuracy, ms) is int8.
Result:         Refuted (example 06's search with the assembly cost table, seed 0, M3 Max for training, cycles from the emulated eZ80). The budget, the hand-picked model's time, fell from 55.41 ms to 14.51 ms (3.8 times faster with the assembly). Undominated on (accuracy, ms): int8 at widths 8, 16 and 24 only. At every width int8 is still the fastest (width 16: int8 11.28 ms, ternary 12.15, int4 12.23) and the most accurate. Best: int8 35 -> 24 -> 10, 0.927 (0.912 on 3,000 held-out digits) in 13.30 ms, against the hand-picked 0.897 (0.904) in 14.51 ms.
Surprise:       The multiply-adds are no longer the cost. In the fitted table a LINEAR costs about 100,000 cycles before it does anything (a = 99,923) and 6,893 per output; a multiply-add is about 120. For the width-8 model that is, by the table: fixed costs 56% of the 9.26 ms, per-output work 28%, multiply-adds 10%. Making the products 5 times faster moved the bottleneck to bookkeeping.
Next:           Find where the 100,000 cycles per operation go (the per-step checks of wgl_step, reading tensor records from flash, 32-bit arithmetic) and the 6,900 per output (requant, the bias in 24 bits, pointer setup). A cycle profile of one LINEAR on the emulator answers it.

### W-023  24-bit arithmetic makes the proof and the learning step cheap     status: refuted
Claim:          Rewriting the per-weight work of the section 10 proof and of `wgl_learn` with 24-bit sums (which section 10 guarantees are enough) cuts both to under 300 cycles per int8 weight on the emulated eZ80, with every test still giving the same bytes.
Why it might be true: W-006 and W-007 measured about 2,500 and 16,000 cycles per weight; the believed cause is 32-bit multiplies and shifts done in software. A 24-bit add is one instruction, and the assembly multiply-add already runs at about 130 cycles.
Prediction:     Claude p=0.40. (Its cycle guesses on this chip have been too optimistic every time; see the scoreboard.)
Cheapest test:  the proof loop first, as it is the smaller change: rewrite it, run `tests/test_ez80.py` and `experiments/ez80_learning_and_open.py`. An evening.
Kill criterion: over 300 cycles per weight, or any byte different.
Result:         Refuted as worded: true for the proof, not for learning. The proof, summing in 24 bits and reading packed rows a byte at a time: int8 2,526 -> 245 cycles a weight (int4 3,433 -> 396, ternary 3,165 -> 233). Learning with 24-bit arithmetic only: 16,100 -> 6,716 cycles a weight; a two-layer step of example 04 46.4 M -> 19.3 M cycles. The same bytes everywhere (all tests with the emulator; a new test sets packed padding to the largest code at the limit). `experiments/ez80_quick_costs.py`.
Surprise:       The compiled 32-bit loop of the proof called software routines for every compare, AND, shift and add, as the card guessed. In the learning update, 24 bits still leave a software multiply and two shifts by a variable amount (`__imulu`, `__ishl`, `__ishrs`), done twice per weight because a row is checked before it is written.
Next:           W-026 (assembly for the update).

### W-024  Most of a learning step is spent on numbers that don't change      status: refuted
Claim:          Skipping the rows whose gradient is 0 and the terms whose input is 0 makes a two-layer step of example 04 at least 5 times faster on the eZ80, with the same bytes.
Why it might be true: the update of W[o][i] is g[o]·x[i] rounded, which is 0 when either is 0. The input is a 7×5 picture that is mostly 0, and a ReLU leaves many hidden numbers at 0.
Prediction:     Claude p=0.15. The long shot: the output layer's gradient is rarely 0 for every class, and the bound check may still have to visit every weight.
Cheapest test:  count the zero products in the 900 steps of example 04 on the laptop twin first (minutes); build the skip only if over 80% are 0.
Kill criterion: under 80% zero products, or a speed-up under 5×.
Result:         Refuted: 3.2 times faster, not 5. The gate passed first: 89.0% of the 2,592,000 products in the 900 steps of example 04 are 0 (`experiments/zero_products.py`). Skipping rows with g = 0 and terms with x = 0, after W-023: 19.3 M -> 6.0 M cycles a step (403 -> 125 ms); 2,088 cycles a weight. Same bytes: the tests, and 2,000 new programs x 10 steps and 2,500 guarded calls, 0 differences.
Surprise:       Two. The rows with g = 0 are common: 58.7% of the output layer's rows and 71.1% of the hidden layer's. The card bet against this, because a softmax gradient is rarely exactly 0; in 127ths, a confident model's softmax rounds to exactly 0 or 127. And the speed-up is well under what 89% zeros suggests (9 times): a skipped term still costs a load, a compare and adding its old size. Believed, from the compiled loop, not measured apart.
Next:           W-026.

### W-025  The CRC can be done in bytes                                status: confirmed
Claim:          A CRC-32 that keeps its state as four bytes and looks up four 256-byte tables (1 KB) costs under 400 cycles a byte on the emulated eZ80, against 2,673 now, and gives zlib's CRC for every input.
Why it might be true: one step is then four 8-bit table reads and four XORs, which the eZ80 does natively; now each byte takes two 32-bit shifts and XORs that it does in software.
Prediction:     Claude p=0.55.
Cheapest test:  write it, compare with zlib.crc32 on random data on the host, run ez80_quick_costs.py. An hour.
Kill criterion: 400 cycles a byte or more, or any CRC that differs.
Result:         Confirmed: 331.5 cycles a byte, against 2,673 (8.1 times fewer), the same CRC as zlib for every input tried (a new test: lengths 0 to 70,000, whole and in two pieces; and every wgl_open and receipt in the suite). Opening a 10 KB int8 file, with the 24-bit proof: 1.129 s -> 0.130 s. The tables add 1 KB; the demo is 46,773 bytes.
Surprise:       None worth the name: an 8-bit machine likes 8-bit work.
Next:           Done.

### W-026  An assembly update makes learning cost about what a forward pass costs      status: proposed
Claim:          With the per-weight update of `wgl_learn` in eZ80 assembly (one pass that keeps the new master weight in registers, the shift unrolled), a two-layer step of example 04 costs under 2 times one forward pass of the model, with the same bytes.
Why it might be true: after W-023 and W-024 a step costs 6.0 M cycles, most of it in the C loop's calls to software multiply and shift routines; the forward pass already uses assembly and runs at about 130 cycles a product.
Prediction:     Claude p=0.10. The long shot: the check-then-write rule needs two passes over every row that changes, and the C loop's overhead outside the arithmetic is unmeasured.
Cheapest test:  the per-weight part only, in assembly beside runtime/ez80/*.s, against tests/test_ez80_learn.py and ez80_quick_costs.py. A day.
Kill criterion: 2 times the forward pass or more, or any byte different.
Result:
Surprise:
Next:

### W-027  Opening a file that learns is slow because of one search      status: refuted
Claim:          Looking for -128 in the trainable weights with `memchr` instead of a loop with a 32-bit counter cuts the part of `wgl_open` that is neither CRC nor proof, for example 04's file that learns, from 2.19 M cycles to under 0.5 M, with the same refusals.
Why it might be true: that part costs about 0.25 M for files that don't learn; the difference, 1.94 M over 2,880 weights, is about 670 cycles a weight, the price of a software 32-bit compare and add per step of the loop.
Prediction:     Claude p=0.75.
Cheapest test:  change the loop, run tests/test_learn*.py, test_runtime_damage.py and experiments/ez80_learning_and_open.py. Minutes.
Kill criterion: 0.5 M cycles or more, or a file refused differently.
Result:         Refuted, narrowly: 2.19 M -> 0.58 M cycles (3.8 times fewer), not under 0.5 M. All of wgl_open for that file: 94 ms -> 60 ms. The same refusals: the learning tests, the damaged files, and four new cases with -128 at the first and last weight of each layer.
Surprise:       The rest is still about 0.33 M above a file that doesn't learn, in the other checks of section 11 (wgl_kept reads every later operation and tensor once per record). Not measured apart.
Next:           Nothing for now: 12 ms once at start is not worth a card.

### W-028  Learning only the last layer keeps the print                  status: refuted
Claim:          In example 04's stream, learning only the last LINEAR (the hidden layer stays as compiled) keeps held-out printed accuracy within 3 points of where it started and still gains at least 15 points on your hand, on both seeds.
Why it might be true: the printed digits depend on the hidden features; if those stay fixed, only the 10 output rows move, and they are rehearsed on printed digits. The emulator run of W-006 already showed the last layer alone takes the hand from 0.450 to 0.682 on seed 0.
Prediction:     Claude p=0.35. Against it: the output rows alone are where the classes are separated, so moving them for a new hand may cost the print as much as moving both layers did.
Cheapest test:  the twin, both seeds, layers ["2"] against ["0", "2"]. Minutes.
Kill criterion: printed held-out falls more than 3 points, or the hand gains under 15, on either seed.
Result:         Refuted, in the direction the card's own doubt gave (`experiments/last_layer_only.py`, the twin). Seed 0: both layers hand +31.4, printed -8.3; last layer hand +23.2, printed -9.7. Seed 1: both +37.2 and -2.3; last +26.6 and -4.7. The last layer alone forgets more print and learns less of the hand.
Surprise:       Keeping the hidden features fixed doesn't protect the print at all; the forgetting is in the output rows, and with fewer weights moving, each moves further for the same gradient.
Next:           The stream and the rate, not the layers: W-029.

### W-029  The laptop can choose settings for on-device learning that keep the print      status: confirmed
Claim:          Among 9 settings (printed rehearsal of 1 per 2, 1 per 1 or 2 per 1 of your digits; rate 0.05, 0.02 or 0.01; both layers), at least one keeps held-out printed accuracy within 3 points of where it started and gains at least 15 points on your hand, on both seeds.
Why it might be true: seed 1 already loses only 2.3 points with the defaults (W-028); more rehearsal pulls the output rows back towards the print, and a lower rate moves them less per example while 3 passes still add up.
Prediction:     Claude p=0.55.
Cheapest test:  the twin, 9 settings x 2 seeds, 3 passes each. Minutes. The twin is byte-exact, so a setting chosen this way does on the device what it did here, for the same stream.
Kill criterion: no setting meets both bounds on both seeds.
Result:         Confirmed (`experiments/learning_settings.py`, the twin, 14 s). Rate 0.01 passes on both seeds at all three rehearsal shares; with the default share (1 printed per 2 of yours): seed 0 hand +25.4, printed -2.3; seed 1 hand +21.0, printed -1.3. Nothing at 0.05 or 0.02 passes on seed 0 (printed -3.3 at best). Reproduced on two seeds the sweep never saw: rate 0.01 hand +21.4 and +19.6, printed +0.0 and +0.3; rate 0.05 printed -6.7 and -5.0. Example 04 now uses 0.01, with a --rate flag.
Surprise:       The rate is the whole lever; the rehearsal share barely matters (at most 1.6 points of print at a fixed rate). And the hand costs little: 0.05 -> 0.01 gives up about 6 to 16 points on the hand and saves 3 to 7 points of print. The default 0.05 was chosen early by eye, on accuracy on the hand alone: a convention, not an experiment.
Next:           W-030: whether the guard, strict as specified, works at the new rate.

### W-030  At a rate that forgets little, the strict guard learns      status: refuted
Claim:          With example 04 at rate 0.01, `--guard` (batches of 20; a batch is kept only if the 100 kept printed digits are not worse) accepts at least half of its batches and ends within 5 points of unguarded learning on your hand.
Why it might be true: at 0.05 the guard refused 43 of 45 batches because every batch cost the print a little (W-011); at 0.01 a whole stream costs the print 0 to 2 points (W-029), so many batches should cost nothing.
Prediction:     Claude p=0.35. Against it: the kept set is scored to the example, and a batch of 20 at any rate can turn one kept digit; one is enough to refuse.
Cheapest test:  python examples/04_learning_on_device.py --guard, then the same with --rate 0.05 for the baseline. Seconds.
Kill criterion: under half the batches accepted, or more than 5 points behind unguarded on your hand.
Result:         Refuted. At rate 0.01 the guard refused 28 of 45 batches (accepted 17, under half) and ended at 0.540 on your hand against 0.712 unguarded, 17 points behind. Printed held-out ended at 0.913 either way. At 0.05 for comparison: 43 of 45 refused, your hand 0.458 -> 0.436, printed 0.937 -> 0.860. C and the twin the same after every call.
Surprise:       At a rate that forgets little the guard protects nothing (the same 0.913 on print) and only costs the hand. At 0.05 it was worse than useless: the two batches it kept made the hand worse and the print fell 7.7 points while its own kept set never got worse, the overfitting W-011 found.
Next:           The guard stays in the runtime, with its measured limits in the docs; protection comes from settings chosen on the twin (W-029). A guard whose kept set is never trained on, at rate 0.01, would be the fair test, if anyone needs a guard.

### W-031  A setting chosen on one stream keeps its word on another      status: refuted
Claim:          On 4 seeds, the setting `fit.learning` picks from 9 (rates 0.05, 0.02, 0.01 x mixes 1:2, 1:1, 2:1) on one stream of 200 digits of the new hand keeps its word on a second stream it never saw (the same hand, other samples and order): printed held-out within 3 points and the hand up 15 or more.
Why it might be true: W-029 found the rate is the lever and the mix barely matters, so the choice depends on the model and the hand, not on which samples came in which order.
Prediction:     Claude p=0.65. Against it: `best` maximises the gain under the bound, so it sits near the edge of the bound by design, and a second stream can push it over.
Cheapest test:  `experiments/learning_transfer.py`, the twin. Minutes.
Kill criterion: on any seed, the chosen setting on the second stream loses more than 3 points of print or gains under 15 on the hand.
Result:         Refuted, 1 of 4 (`experiments/learning_transfer.py`). Printed on the first stream -> the second: seed 0 (rate 0.01, 1:1) -2.0 -> -3.7; seed 1 (0.05, 1:1) -2.0 -> -3.7; seed 2 (0.05, 2:1) -2.7 -> -6.7; seed 3 (0.02, 1:2) -1.7 -> +1.0. The hand held up on all four (+21.6 to +36.2).
Surprise:       The gain on the hand transfers almost exactly (within 4 points); the forgetting doesn't. Picking the most gain under a bound picks a setting at the edge of the bound, and the noise of one stream is enough to push it over. Two of the misses are 0.7 points over, near the noise of 300 test digits; seed 2 is 3.7 over and is not noise. `fit.learning` as built promises more than it can keep.
Next:           W-032: judge each setting on several streams made from the samples the engineer already has.

### W-032  Judged on resampled streams, the choice keeps its word        status: refuted
Claim:          If `fit.learning` judges each setting by the worst of 4 streams (the samples as given, and 3 resamples of them with replacement, in shuffled order), the setting it picks keeps its word on a second stream of new samples on at least 7 of 8 seeds (printed within 3 points, the hand up 15 or more).
Why it might be true: the resamples show each setting's spread using only the samples the engineer has; a setting at the edge of the bound on one stream is over it on some resample and so isn't picked.
Prediction:     Claude p=0.40. Against it: resamples of the same 200 samples share their samples, so they may spread less than truly new samples do; and the worst of 4 is itself noisy.
Baseline, run alongside: one stream with half the bound (1.5 points), the boring fix. Claude p=0.35 that it meets the same bar.
Cheapest test:  `experiments/learning_transfer.py` extended to 8 seeds, the three ways. A few minutes on the twin.
Kill criterion: under 7 of 8.
Result:         Refuted, 2 of 8; the half-bound baseline 3 of 8, one stream 3 of 8 (`experiments/learning_transfer.py`, 8 seeds, 5 minutes). Counting only the promise the tool makes, the print: worst of 4 chose a setting on 4 seeds and broke the bound on 1 (seed 7, -4.3 on the second stream); half bound chose on 5 and broke 1 (seed 1, -3.3); one stream chose on 7 and broke 3 (seeds 0, 1, 7: -3.7, -3.3, -4.3). The other misses were refusals (no setting qualified) or a hand gain of 11 to 13. On seed 3 no setting at any rate kept the print within 3 points.
Surprise:       Seed 7 passed the worst of 4 streams and still lost 4.3 on a fifth: resamples of the same 200 samples spread less than new samples do. A bound of 3 points on 300 printed test digits is close to what one stream's luck moves. The tool can't make that promise; it can only measure it on the stand-in, more often refusing than wrongly promising when judged on several streams.
Next:           `fit.learning` keeps `streams` (fewer broken promises, more refusals) and its docs say what was measured. A real fix needs the spread of new samples, which the engineer doesn't have; a larger stand-in, or the bound on a confidence interval, are the candidates. Not now.

### W-033  Part of what moved was the ruler                                status: refuted
Claim:          With 2,000 printed test digits in place of 300 (and the same 8 seeds, 9 settings and one stream), the setting `fit.learning` picks keeps the 3-point bound on the print on a second stream on at least 7 of the seeds where it picks anything.
Why it might be true: two learned models are compared on the same test digits, and with 300 of them the gap between two streams is measured to about 1.5 points; the misses in W-032 were 0.3 to 1.3 points over.
Prediction:     Claude p=0.30. Against it: W-031's seed 2 moved 4 points, far more than the ruler; part of the spread is real, and a better ruler only shows it more clearly.
Cheapest test:  `experiments/learning_transfer.py` with keep_test of 2,000. About 15 minutes on the twin.
Kill criterion: the bound broken on 2 or more of the seeds where a setting is picked.
Result:         Refuted, 5 broken of 8 picked (`experiments/learning_transfer.py 2000 "one stream"`, 92 s). Printed held-out on the second stream: -3.2, -3.4, -4.1, -1.0, -1.8, -1.1, -3.1, -4.5 (seeds 0 to 7). The hand gained 16.2 to 34.4 on every seed.
Surprise:       The finer ruler made the tool pick on every seed (with 300 digits it found nothing on seed 3), but the misses stayed: 0.1 to 1.5 points over. Most of what moves between streams is the stream, not the ruler, so a margin has to come from the spread between streams.
Next:           W-034: judge on disjoint folds of the samples with a prediction bound, and lower rates and more passes in the grid.

### W-034  Folds and a prediction bound make the choice carry (design seeds)      status: confirmed
Claim:          With 2,000 printed test digits, each setting judged on 4 streams (the samples as given and 3 disjoint folds of them, each cycled to the full length), a setting kept only if the upper 95% prediction bound of its print loss over those streams is at most 3 points, and rates 0.05 to 0.002 with 3 or 5 passes in the grid: on seeds 0 to 7, the picked setting breaks the 3-point bound on a second stream on at most 1 of the seeds where it picks, and it picks on at least 6.
Why it might be true: W-033 says the spread between streams is real; folds share no samples, and a third of the data spreads more than all of it, so the bound should be conservative. Lower rates give models that forget too fast at 0.01 a setting to pick.
Prediction:     Claude p=0.45. Against it: with 4 streams the spread is itself poorly measured, and folds cycled 3 times may forget in a different way from the real stream.
Cheapest test:  `experiments/learning_transfer.py`, a "folds" way. About 20 minutes on the twin. These seeds shaped the design, so a pass here is followed by an acceptance run on 16 fresh seeds (W-035) before anything is claimed.
Kill criterion: 2 or more broken, or fewer than 6 picked.
Result:         Confirmed as worded (`experiments/learning_transfer.py 2000 folds`, seeds 0 to 7, 56 to 59 s a model). Picked on 7 of 8 (none on seed 2); the print bound broke on 0 of 7: printed on the second stream -0.9, -1.0, +0.1, -0.8, -1.2, -1.0, -1.1. But the tool now buys that with the hand: it picked rates 0.005 and 0.002 on 4 seeds, and the hand gained +14.6, +9.6, +4.2, +12.4 there (+15.4 to +28.6 on the others). Only 3 of 8 meet both targets.
Surprise:       The bound is far too cautious: it said up to 2.4 to 2.9 points could be lost where about 1 was. Each choice took under a minute, half the budget.
Next:           W-035: is it the folds (a third of the samples, repeated 3 times) that forget more than a real stream? If so, centre the bound on the stream as given and take only the spread from the folds.

### W-035  Folds forget more than a real stream                              status: refuted
Claim:          Over every row of the folds run on seeds 0 to 7, the mean print loss of the 3 fold streams exceeds the loss of the stream as given by at least 1 point on average, and a second stream of new samples loses within 0.5 points of the stream as given on average.
Why it might be true: a fold has 67 samples seen 9 times in 3 passes instead of 200 seen 3 times; repeating few samples moves the weights further along the same few directions, which is what costs the print.
Prediction:     Claude p=0.55.
Cheapest test:  the same run, printing each row's loss on each stream, and the second stream for the picked rows. About 8 minutes.
Kill criterion: the fold excess under 1 point.
Result:         Refuted (`experiments/fold_excess.py`, 160 rows over seeds 0 to 7). The folds lose only +0.22 points more than the stream as given on average (per seed -0.80 to +1.10). A second stream of new samples loses +0.01 more than the stream as given on average, with an sd of 1.10 points (per seed, mean -0.87 to +1.44, sd 0.58 to 0.98).
Surprise:       The second half of the claim held: the stream as given is an unbiased guess of a new stream, give or take 1.1 points. So the caution in W-034 isn't the folds; it is estimating each row's spread from 4 streams, where the 95% factor is 2.63 sd instead of about 1.65. The spread looks alike across the rows of one model, so it can be pooled.
Next:           W-036, a pooled bound. And a sober number: to keep 3 points at 95% with an sd of 1.1, a row may lose about 1.2 points on the stream as given; rate 0.01 loses about 2. Rate alone may not reach the hand target on every model.

### W-036  A pooled bound keeps the print and the hand                     status: refuted
Claim:          With bound="pooled" (a row's loss on the stream as given, plus 1.645 times the root mean square of every fold-minus-given loss over all rows of the call), on seeds 0 to 7: the print bound breaks on a second stream on at most 1 of the seeds where a setting is picked, a setting is picked on at least 6, and the hand gains at least 15 on the second stream on at least 6.
Why it might be true: W-035 says the given stream is unbiased with an sd of about 1.1 points, alike across rows; pooling measures that sd from about 60 differences instead of 4, so the margin falls from about 2.5 points to about 1.8.
Prediction:     Claude p=0.25. Against it: 1.8 points of margin still leaves about 1.2 points of loss to spend, and W-029 says rates that lose that little gain about 15 on the hand: right at the target.
Cheapest test:  `experiments/learning_transfer.py 2000 pooled`, seeds 0 to 7. About 8 minutes.
Kill criterion: any of the three counts missed.
Result:         Refuted on the hand, 5 of 8 (`experiments/learning_transfer.py 2000 pooled`, 55 s a model). Picked on 8 of 8; the print bound broke on 0 of 8 (second stream -0.0 to -2.8). The hand on the second stream: +18.8, +18.6, +11.2, +7.4, +16.4, +5.0, +28.6, +19.6.
Surprise:       The promise about the print now holds on 15 of 15 picks over W-034 and W-036. What fails is the trade: on seeds 2, 3 and 5 no constant rate that keeps the print within the bound gains 15 on the hand. That is a limit of constant rates, not of the tool.
Next:           W-037: let the rate fall pass by pass. Needs no change to the runtime: between passes an app resumes the learn memory in a second file compiled at a lower rate.

### W-037  A rate that halves every pass buys the hand back                status: refuted
Claim:          Adding three halving schedules to the pooled grid (start at 0.04, 0.02 or 0.01, halve after every pass) gives, on seeds 0 to 7: picks on at least 7, the print bound broken on at most 1 of them on a second stream, and the hand up 15 or more on the second stream on at least 7.
Why it might be true: W-019 found the print falls early in a stream and is partly won back. A high first pass learns the hand fast; later passes at a falling rate let the rehearsed print pull back with less new damage. Schedules like this are the standard way to settle SGD (reported elsewhere, floats).
Prediction:     Claude p=0.30. Against it: the damage to the print is done in the first pass, at the high rate, and later slow passes may not undo it.
Cheapest test:  schedules in `fit.learning` (a rate given as a tuple is a rate per pass), simulated on the twin by resuming the learn memory in a program compiled at each pass's rate, which is what the device would do with one file per rate. Seeds 0 to 7, about 15 minutes.
Kill criterion: any of the three counts missed.
Result:         Refuted (`experiments/learning_transfer.py 2000 schedules`, 90 to 113 s a model). Picked on 8 of 8, the print bound held on 8 of 8, the hand reached 15 on 5 of 8: the same seeds as W-036 fell short (2: +11.2, 3: +7.4, 5: +6.0). A schedule was picked on 2 seeds (5 and 6) and did no better there than W-036's constant rate (seed 6: +25.4 against +28.6).
Surprise:       Nothing moved seeds 2, 3 and 5: constant rates from 0.05 to 0.002, 3 or 5 passes, three mixes and halving schedules. For those models the targets can't be met together by how the device is told to learn; it is the model. The print promise has now held on 23 of 23 picks (W-034, W-036, W-037).
Next:           The tool should say so instead of picking a setting that misses the hand: a `least_gained` target, then the acceptance run on fresh seeds (W-038). Schedules stay in the tool but out of the default grid. Changing what the device does when it learns (an anchor to the shipped weights) is the lever left for those models.

### W-038  It keeps its word or says no (acceptance, fresh seeds)          status: refuted
Claim:          On 16 seeds never used in design (8 to 23), `fit.learning` with 2,000 printed test digits, folds=3, bound="pooled", most_forgotten=0.03 and least_gained=0.15, over rates 0.05 to 0.002, 3 or 5 passes and two mixes, keeps both targets on a second stream of new samples (print within 3 points, the hand up 15 or more) on all but at most 1 of the seeds where it picks, and picks on at least 8.
Why it might be true: the print bound held on 23 of 23 picks on the design seeds; the hand gain carried to a new stream within about 4 points (W-031), and judging it by the worst stream (folds learn from a third of the samples) leaves room.
Prediction:     Claude p=0.50. Against it: these are new models, and the pooled spread was designed on seeds 0 to 7; and 15 points on the worst stream may be so strict it picks on fewer than 8.
Cheapest test:  `SEEDS=8-23 experiments/learning_transfer.py 2000 accept`. About 20 minutes.
Kill criterion: 2 or more picks that miss a target on the second stream, or fewer than 8 picks.
Result:         Refuted: picked on 0 of 16 (`SEEDS=8-23 experiments/learning_transfer.py 2000 accept`, 56 to 72 s a model). The cause is a design error of mine, found by printing the rows of seeds 8 and 0: `least_gained` was judged on the worst stream, which is always a fold, and a fold learns from 67 samples and gains 10 to 25 points less on the hand than the samples as given (seed 0, rate 0.005, 5 passes: +22.0 as given, +8.6 on the worst fold; W-036 measured +18.8 for it on a fresh stream). So almost nothing could pass.
Surprise:       Folds are a fair stand-in for a new stream on the print (W-035: +0.22 points) and a badly biased one on the hand. What a few samples teach the old kind to forget doesn't depend much on how many there are; what they teach the new kind does. I should have measured the folds' hand gain before using it.
Next:           W-039: what predicts the hand gain on a fresh stream. The fresh seeds 8 to 23 are spent for this design and the next acceptance run needs new ones (24 to 39).

### W-039  The samples as given predict the hand on a new stream; the folds give its spread      status: confirmed
Claim:          Over every row of the folds grid on seeds 0 to 7 (160 rows): a fresh stream's hand gain minus the given stream's is within 2 points on average with an sd of at most 3 points; and the sd of the fold-minus-given hand gains, after taking out their mean, is at least as large as that fresh sd, so it can serve as a conservative spread.
Why it might be true: W-031 saw the hand carry to a new stream within 4 points on 4 seeds. Folds differ from the given stream by their samples as well as by how few they are; the second part only shifts their mean.
Prediction:     Claude p=0.40 for both parts together (0.65 for the first alone).
Cheapest test:  `experiments/fold_excess.py` with the hand gain per stream. About 13 minutes.
Kill criterion: either part fails.
Result:         Confirmed (`experiments/fold_excess.py`, 160 rows, seeds 0 to 7). The hand on a fresh stream minus the hand on the samples as given: -0.70 points on average, sd 2.20 (per seed, mean -2.99 to +0.30). The folds minus the given stream: -8.21 on average, centred sd 5.81, so as a spread they are conservative but too wide to use (a 95% margin of 9.6 points).
Surprise:       The two targets want different stand-ins. For the print, the folds are fair (W-035) and give the spread; for the hand, the samples as given are fair and the folds are not.
Next:           Judge the print by the pooled 95% bound (a promise: forgetting is what the owner can't see) and the hand by its gain on the samples as given (an expectation: too little learning shows). Acceptance on fresh seeds: W-040.

### W-040  It keeps its word or says no (acceptance, seeds 24 to 39)      status: refuted
Claim:          On 16 seeds never used in design (24 to 39), `fit.learning` with 2,000 printed test digits, folds=3, bound="pooled", most_forgotten=0.03 and least_gained=0.15 judged on the samples as given, over rates 0.05 to 0.002, 3 or 5 passes and two mixes: picks on at least 6; of the picks, at most 1 loses more than 3 points of print on a second stream of new samples; and at most 1 gains on the hand more than 5 points below what it gained on the samples as given.
Why it might be true: on seeds 0 to 7 the print bound held on 23 of 23 picks, and a fresh stream's hand was -0.7 points from the given one, sd 2.2, so 5 points is about 2 sd.
Prediction:     Claude p=0.55. Against it: the pooled bound and this rule were shaped on 8 seeds; picking the most gain is a winner's curse on the hand too, which may push the fresh hand under by more than 5.
Cheapest test:  `SEEDS=24-39 experiments/learning_transfer.py 2000 accept`. About 20 minutes.
Kill criterion: fewer than 6 picks, or 2 or more misses of either kind.
Result:         Refuted on the count of picks: 5 of 16, not 6 (`SEEDS=24-39 experiments/learning_transfer.py 2000 accept`, 56 to 68 s a model). Every promise held: of the 5 picks, the print missed on 0 (second stream -0.3 to -1.5) and the hand fell more than 5 points under its gain as given on 0 (+13.8, +28.0, +20.0, +18.0, +14.2 against +15.2, +28.0, +17.8, +16.8, +15.4 as given). 3 of the 5 reached 15 on the hand on the second stream.
Surprise:       The tool now keeps its word or says no: the print promise has held on 28 of 28 picks over W-034 to W-040. But it says no on 11 of 16 fresh models, against 3 of 8 on the design seeds. The goal (15 points on the hand, at most 3 lost on the print, at 95%) is out of reach for most of these models by any learning setting tried.
Next:           What to change is now the model or the learning rule, not the setting: W-041 and W-042. `fit.learning` is published as it is, with these numbers.

### W-041  An anchor to the shipped weights widens what can be reached      status: proposed
Claim:          If every 10 learning steps each learned master weight moves one step towards its value in the shipped file, `fit.learning` (as in W-040, with the anchor in the twin) picks on at least 10 of 16 fresh seeds while keeping both promises on all but 1 pick.
Why it might be true: the anchor puts a ceiling on how far the weights can drift, which is what costs the print; the hand needs only a part of that drift. It is an integer cousin of L2-SP and EWC (reported elsewhere, floats), and on the device it costs one compare and add per weight every 10 steps, about 1% of a step (believed), reading the shipped weights from archive memory.
Prediction:     Claude p=0.25.
Cheapest test:  the anchor simulated on the learn memory in Python between steps (no C yet), on seeds 40 to 55. About an hour to write, 25 minutes to run. C and the twin only if it pays.
Kill criterion: fewer than 10 picks, or 2 or more broken promises.
Result:
Surprise:
Next:

### W-042  A model trained for the variety it will meet needs less learning     status: proposed
Claim:          Trained with each digit drawn by a random hand (strokes moved, thickened and thinned at random, not only shifted and noised), the shipped model is within 5 points of the current one on printed digits and already gets at least 15 points more of the new hand before any learning, on 6 of 8 seeds.
Why it might be true: most of what the device learns is that the same digit can be drawn other ways, which can be taught before shipping, where it costs nothing on the device.
Prediction:     Claude p=0.15 (a long shot: 35 by 7 pixels leaves little room for variety that isn't another digit).
Cheapest test:  a training-data change and the before-learning accuracy, seeds 0 to 7. An hour.
Kill criterion: the hand under +15 before learning on 3 or more seeds, or the print down more than 5 points.
Result:
Surprise:
Next:

## Scoreboard

| Card | Claude's p | Outcome |
|---|---|---|
| W-001 | 0.85 | confirmed |
| W-002 | 0.70 | confirmed |
| W-003 | 0.90 | confirmed |
| W-004 | 0.55 | confirmed |
| W-005 | 0.10 | refuted |
| W-006 | 0.60 | refuted (42x, not under 4x) |
| W-007 | 0.85 | refuted (5.4 s, not under 1 s; the p=0.55 for under 0.15 s also refuted) |
| W-008 | 0.70 | confirmed for int8 as worded (refuted for int4 and ternary) |
| W-009 | 0.60 | refuted (5.2x, not 10x; int4 within 1.15x confirmed at p=0.40) |
| W-011 | 0.45 | refuted |
| W-012 | 0.85 | confirmed |
| W-013 | 0.50 | refuted (rule-dependent) |
| W-014 | 0.60 | refuted |
| W-015 | 0.55 | confirmed |
| W-016 | 0.15 | refuted |
| W-017 | 0.40 | refuted |
| W-018 | 0.25 | refuted |
| W-020 | 0.45 | refuted |
| W-021 | 0.50 | refuted |
| W-022 | 0.20 | refuted |
| W-023 | 0.40 | refuted (the proof 245 cycles a weight; learning 6,716) |
| W-024 | 0.15 | refuted (3.2x, not 5x; the gate, 89% zeros, passed) |
| W-025 | 0.55 | confirmed (332 cycles a byte) |
| W-019 | 0.20 | refuted (no pass accepted at s = 2) |
| W-027 | 0.75 | refuted (0.58 M cycles, not under 0.5 M) |
| W-028 | 0.35 | refuted (the last layer alone forgets more) |
| W-029 | 0.55 | confirmed (rate 0.01, reproduced on two more seeds) |
| W-030 | 0.35 | refuted (17 of 45 accepted) |
| W-031 | 0.65 | refuted (1 of 4) |
| W-032 | 0.40 | refuted (2 of 8) |
| W-032 baseline | 0.35 | refuted (3 of 8) |
| W-033 | 0.30 | refuted (5 broken of 8) |
| W-034 | 0.45 | confirmed as worded (0 broken of 7; the hand lost instead) |
| W-035 | 0.55 | refuted (folds +0.22, not +1) |
| W-036 | 0.25 | refuted (the hand 5 of 8; the print 8 of 8) |
| W-037 | 0.30 | refuted (the same 3 seeds short on the hand) |
| W-038 | 0.50 | refuted (0 picks of 16: my error, the hand judged on folds) |
| W-039 | 0.40 | confirmed (fresh hand -0.70, sd 2.20) |
| W-040 | 0.55 | refuted (5 picks of 16; every promise held) |

Thirty-nine predictions are settled: 11 confirmed, 28 refuted. The probabilities add up to 18.75, so Claude expected about 19 to come true and 11 did. Brier score 0.193 (always saying 0.5 would score 0.25).

| Claude's p | Cards | Came true |
|---|---|---|
| 0.70 to 0.90 | W-001, W-002, W-003, W-007, W-008, W-012, W-027 | 5 of 7 |
| 0.50 to 0.65 | W-004, W-006, W-009, W-013, W-014, W-015, W-021, W-025, W-029, W-031, W-035, W-038, W-040 | 4 of 13 |
| 0.35 to 0.45 | W-011, W-017, W-020, W-023, W-028, W-030, W-032, W-032 baseline, W-034, W-039 | 2 of 10 |
| 0.10 to 0.30 | W-005, W-016, W-018, W-019, W-022, W-024, W-033, W-036, W-037 | 0 of 9 |

The split is by kind of claim. Claims that follow from arithmetic (the same bytes everywhere, bounds that hold, an exhaustive check that is fast) came true every time. Claims about how a system behaves when it runs (how fast assembly is, how robust a trained model is, whether learning forgets, whether a laptop keeps still) came true 7 times in 35, at a mean prediction of 0.44. The worst misses are cycle counts on the eZ80: W-006, W-007 and W-009 were off by 5 to 80 times, always too optimistic. Claude's sense of what an instruction costs comes from 32- and 64-bit machines. So Claude is overconfident in the middle on empirical claims: on this hardware, a 0.5 empirical guess has come true about one time in four. The long shots (under 0.20) have not come true yet (0 of 6), though W-024 came closer than its 0.15 suggested: its unlikely premise (rows with a gradient of exactly 0) held, and only the speed-up fell short. One correction did work: the one cycle card written after reading the compiled code (W-025) came true.
