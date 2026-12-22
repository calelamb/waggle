# Proofs: what does the model do on inputs you never tried?

A test set tells you what a model does on the inputs in it. A proof tells you what it does on **every** input in a set you name. The answer is about the integer program, the bytes that run on the device. The float model it came from is not looked at.

## First proof

```python
from waggle import prove

box = prove.Box.around(program, x, eps=2)         # every number of x, up to 2 stored steps either way
verdict = prove.prove(program, box, prove.Class(3))
verdict.status                                    # "proved", "false" or "unknown"
if verdict.status == "false":
    verdict.counterexample.inputs                 # stored numbers that break it
    verdict.counterexample.answer                 # what the model said
else:
    prove.check(program, box, prove.Class(3), verdict.certificate)    # True
```

`"unknown"` means the budget (`seconds=60.0`, `nodes=100_000`) ran out. It says nothing about the model.

## Stored numbers

Every set and every property uses the numbers the device holds, not real values. For an int8 input, real value = scale × stored number, and the scale is `program.tensors[program.inputs[0]].scale`. `Box.around` and `Points` also take floats, rounded as `Interpreter.run` rounds them.

## Sets of inputs

| Set | Means |
|---|---|
| `Box(lo, hi)` | every number between `lo` and `hi`. A number spreads over everything, an array is for the one input, a tuple has one entry per input. |
| `Box.around(program, x, eps)` | within `eps` stored steps of `x`, per number, clipped to the type |
| `Box.all(program)` | everything the device answers: every number of the type, ids only as far as their table goes |
| `Points(arrays)` | a list of inputs, `[N, *shape]` |
| `Points.flips(x, k, low, high)` | every input that differs from a two-valued `x` in at most `k` places |

## Properties

| Property | Holds when |
|---|---|
| `Class(c)` | the answer is `c` |
| `Never(c)` | the answer is never `c` |
| `Range(lo, hi, output=0)` | every number of that output is in [lo, hi] |
| `Where(fn)` | `fn(outputs)` returns `True` for every row of a batch |

The answer is the first largest number of the class output: the ARGMAX's input if the program ends in ARGMAX, else output 0. A model whose class output has several rows has no single answer, and `Class` and `Never` refuse it.

`Where` can't be judged from bounds, so every point is run. Keep its set small.

## State

By default the state is zero, as after `wgl_start`. A proof is about **one call**. With `state="any"` every state number may be anything its type holds, so the proof covers any call of a sequence. State numbers are then searched like inputs, and the counterexample shows them. It may be a state the model can never reach.

`state="any"` is refused for a program that reads arena bytes before writing them, because it would see leftovers of earlier calls. The exporter doesn't write such programs.

To prove a model that learned on the device, prove `wg.export.with_learned(program, block)`.

## How it works

1. **Bounds.** For a box, work out the lowest and highest whole number every tensor can hold. If that settles the property, the box is done.
2. **Try a few points:** the centre, the lowest and highest corners, and 30 corners drawn with the node number as seed. If the property fails at one, that is the counterexample. A near tie usually breaks in a corner.
3. **Small box.** Up to `enumerate_below` points (default 4,096) are all run.
4. **Else split** the widest number in the middle, lower half first.

The order is fixed, so the same question gives the same answer and certificate. On a finite box the search always ends.

The certificate is the split tree: `("S", input, number, cut)`, `("B",)` for a box that bounds settle, `("E",)` for a box whose points are all run. `prove.check` replays it without the search. To trust a proof you need `bounds`, `evaluate` and that short replay (`check` in `waggle/prove/search.py`), not the search.

`prove.bounds(program, box)` and `prove.evaluate(program, batch)` can be used on their own. `evaluate` gives, row by row, what `Interpreter.run` gives.

## Command line

`waggle prove` is added by `waggle.prove.cli.add_command`; `python -m waggle.prove.cli prove ...` runs it on its own.

    waggle prove MODEL.wgl --around X.npy --eps 2
    waggle prove MODEL.wgl --around X.npy --flips 1 --low 0 --high 127
    waggle prove MODEL.wgl --all --never 2
    waggle prove MODEL.wgl --all --range -100 100 --output 0

`--around` makes one proof per row of X. Without `--class`, `--never` or `--range`, the claim is that the model keeps the answer it gives for that row. `--low` and `--high` default to the smallest and largest number in X. `--save CX.npy` keeps the counterexamples. `--any-state`, `--seconds` and `--nodes` are as above.

Exit status: 0 all proved, 1 any refuted, 3 any unknown (and none refuted), 2 the question could not be asked.

## What to expect

All numbers: measured on an Apple M3 Max, Python 3.12.5, NumPy 2.5.5.

**A thermostat** (`examples/05_prove_a_thermostat.py`, 2 → 16 → 16 → 3, int8). The claim: never HEAT when the room is 20 or more steps too warm, a box of 27,540 inputs.
- The first model was false. Two counterexamples, added to training, gave a model that is proved.
- The final proof ran 6,918 inputs (25.1%) in 0.006 s. With `enumerate_below=64` it ran 782 in 0.023 s.
- All 65,567 runs of a `Box.all` proof that bounds can't shortcut (every input once, plus the points tried before each split) took 0.032 s, before corners were added; 0.037 s after.
- How many inputs must be run depends on the model. With an earlier, gentler rule in the same example, the first model was proved from bounds alone with none.

**Digits** (`experiments/prove_digits_flips.py`, 35 → 24 → 10, int8, accuracy 0.903).
- 88 of 300 test digits (29.3%) are proved to keep their answer under any one flipped pixel.
- 6 of 300 (2.0%) under any two.

So one wrong pixel is often enough to change this model's mind. 12.5% of all single flips do. That is the kind of thing a test set doesn't say.

Proofs get harder as the inputs get wider. The search splits one number at a time, and bounds forget how numbers depend on each other. A box of many wide numbers can end as `"unknown"`.

## Not covered

Sequences of calls, timing, and the float model. A proof assumes the runtime computes as the Python interpreter does. The equivalence tests support that for accepted files; they don't prove it.

Bit-exact verification of quantized networks is a research field. See DESIGN.md, section 14, for the prior work.
