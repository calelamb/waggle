# Waggle lab notebook

Predictions are written **before** the test runs and never edited afterward. Results are added below them. Labels: *measured here* (we ran it), *reported elsewhere* (cite it), *believed*.

---

### W-001  Same bytes on a 24-bit machine                    status: proposed
Claim:          Every file the runtime accepts gives the same output bytes on the emulated eZ80 (24-bit sums) as in the Python interpreter, over 2,000 random programs.
Why it might be true: after the load-time bound (DESIGN 10) no sum can pass 22 bits, and the rest is integer arithmetic with defined rounding.
Prediction:     Claude p=0.85 that it holds on the first full run after the bound is in. Most likely failure if not: a place where C promotes to `int` (24 bits on the eZ80) and the host's 32-bit `int` hides an overflow.
Cheapest test:  tests/test_ez80.py, random programs from tests/randprog.py, cemu-headless with a stub ROM. Mac, under an hour.
Kill criterion: one accepted file with different bytes that we can't trace to a fixable bug.
Result:
Surprise:
Next:

### W-002  The bound refuses no real model                   status: proposed
Claim:          With the worst-case bound (128 for every activation), the five example models still compile, and lose less than 1 point of accuracy (or 5% relative error for the GRU).
Why it might be true: typical rows have mean |w| far below 127, and the exporter can make int8 weights coarser where a row is too large.
Prediction:     Claude p=0.70.
Cheapest test:  the accuracy table in tests/test_compile.py, before and after.
Kill criterion: a model that must lose more than 1 point, or can't be compiled.
Result:
Surprise:
Next:

### W-003  The C and Python learning steps agree             status: proposed
Claim:          For 1,000 random learnable programs × 20 steps each, the learn block and the outputs are the same bytes in C and Python after every step.
Prediction:     Claude p=0.90 once the tests exist (p=0.5 that the first try passes).
Cheapest test:  tests/test_learn.py against runtime/host.py. Minutes.
Kill criterion: none: a disagreement is a bug to fix, not a refutation. Recorded to keep the score honest.
Result:
Surprise:
Next:

### W-004  Integer learning is close to float learning        status: proposed
Claim:          Fine-tuning only the last layer on the device (int16 masters, batch 1, integer SGD) ends within 3 points of float SGD on the same head, same data order, on a held-out set.
Why it might be true: int16 masters give 256 steps per int8 weight step, so small updates are not lost; the gradient is quantized to 1/127, which is coarse but unbiased-ish near the decision boundary.
Prediction:     Claude p=0.55.
Cheapest test:  examples/04_learning_on_device.py: digits, a frozen feature layer, a new head trained from zero on a shifted font. Mac, an evening.
Kill criterion: more than 3 points worse on two seeds.
Result:
Surprise:
Next:

### W-005  Long shot: no master weights at all                status: proposed
Claim:          Updating the int8 weights directly (no int16 masters, the same rounding) learns within 3 points of int16 masters, so learn memory could shrink from 3 to 1 byte per weight.
Why it might be true: with batch 1 and a large enough rate, many updates are a whole step anyway.
Prediction:     Claude p=0.10. Deterministic rounding throws away every update smaller than half a step, which should stall learning near the end.
Cheapest test:  the same script as W-004 with the Python twin changed to shift 0. An hour.
Kill criterion: more than 3 points worse.
Result:
Surprise:
Next:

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
