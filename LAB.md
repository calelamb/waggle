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

### W-006  A learning step is cheap on the eZ80              status: proposed
Claim:          One `wgl_learn` for a 64→10 head costs less than 4 times one forward pass of that LINEAR on the emulated eZ80.
Why it might be true: forward is out·n multiply-adds; the update is out·n multiply, shift, clamp and a shift for W, plus the bound check (out·n adds). Roughly 3×.
Prediction:     Claude p=0.60.
Cheapest test:  cycle counts from the emulator harness. Minutes, once stream B exists.
Kill criterion: more than 4×.
Result:
Surprise:
Next:

### W-007  The load-time proof is cheap enough to leave on     status: proposed
Claim:          Checking the section 10 bound for 100 KB of int8 weights in `wgl_open` takes under 1 s on the emulated eZ80 at 48 MHz.
Why it might be true: one read, one absolute value and one 24-bit add per weight; ez80-clang -Oz should need about 30-60 cycles for that, so 3-6 M cycles, 0.06-0.12 s.
Prediction:     Claude p=0.85 under 1 s; p=0.55 under 0.15 s.
Cheapest test:  a LINEAR with 100 KB of weights through the stream B harness: cycles of wgl_open minus a model with the same CRC work and no weights. Minutes.
Kill criterion: over 1 s.
Result:
Surprise:
Next:

### W-008  The checksum, not the proof, is the slow part of opening a file     status: proposed
Claim:          For the same 100 KB file, the CRC-32 in `wgl_open` costs more cycles than the sum bound.
Why it might be true: the CRC works on 32-bit values, which the eZ80 handles in software (its registers are 24-bit), two table steps per byte.
Prediction:     Claude p=0.70.
Cheapest test:  the same run as W-007, with the CRC and the bound timed apart.
Kill criterion: the bound costs more.
Result:
Surprise:
Next:

### W-009  Assembly dot products are an order of magnitude faster     status: proposed
Claim:          eZ80 assembly for `wgl_dot_i8` needs at most 60 cycles per multiply-add on the emulated eZ80 (the portable C build measured about 650, stream B, 22 Dec), and gives the same bytes on every random program.
Why it might be true: `mlt` multiplies 8 × 8 bits in hardware; a loop of two loads, a sign fix, a multiply and a 24-bit add is about 30-50 cycles. The C build calls a library routine for every product.
Prediction:     Claude p=0.60 for ≤ 60 cycles; p=0.80 for at least 10× faster than C; p=0.40 that int4 gets within 1.5× of int8 (unpacking nibbles costs).
Cheapest test:  the stream B harness with the assembly kernels linked in place of the C ones; single-LINEAR programs of several sizes. An afternoon.
Kill criterion: less than 5× faster.
Result:
Surprise:
Next:

### W-010  Long shot: masterless learning with seeded stochastic rounding     status: proposed
Claim:          Without master weights, rounding each update up or down at random (xorshift seeded in the learn block, the same numbers in C and Python, so the twin stays exact) learns within 3 points of int16 masters at lr 0.005 with 10 passes, where deterministic rounding lost 12-16 points (W-005). Learn memory would drop from 3 to about 1 byte per weight.
Why it might be true: stochastic rounding is unbiased, so small updates survive on average; it is the standard fix in low-precision training (reported elsewhere: Gupta et al. 2015, NITI).
Prediction:     Claude p=0.45. Against it: batch 1 and int8 resolution give a lot of noise per step, and the bias is far from the only problem near the end of training.
Cheapest test:  a third rule in experiments/learning_int_vs_float.py. An hour. Only if it wins does it go into the runtime.
Kill criterion: more than 3 points behind int16 on either seed.
Result:
Surprise:
Next:

### W-011  Guarded learning keeps what it knew                  status: proposed
Claim:          In example 04 (both layers learning, lr 0.05, 3 passes over 200 digits of a new hand), guarded learning in batches of 20 with the 100 kept printed digits as the guard ends with printed accuracy (on 300 held-out printed digits) within 2 points of where it started, and with accuracy on the new hand within 5 points of unguarded learning with rehearsal (0.772 on seed 0).
Why it might be true: the guard refuses exactly the batches that hurt the kept set, and the kept set stands for the printed font.
Prediction:     Claude p=0.45. Against it: a guard on 100 examples overfits them; held-out printed digits can still drop, and refusing batches slows learning on the new hand.
Cheapest test:  example 04 with the guard, two seeds. Minutes, once the guard exists.
Kill criterion: held-out printed accuracy drops by more than 2 points, or the new hand ends more than 5 points below unguarded learning.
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

Five settled cards are too few to score. So far the confirmed ones had p ≥ 0.55 and the long shot failed, but its first half (big rates) came true: the next long shots should name their regime.
