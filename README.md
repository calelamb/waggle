<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="brand/logo-dark.svg">
    <img src="brand/logo.svg" alt="Waggle" width="360">
  </picture>
</p>

<p align="center"><b>Machine learning for very small computers.</b><br>
Know what your model will do on the device before you flash it: the same bytes, the time, the memory,<br>
and a proof of what it answers on every input you name.</p>

---

A honeybee has about a million neurons and still tells the hive where the flowers are. Waggle is for machines like that: a TI-84 Plus CE (eZ80, 48 MHz, 24-bit registers, about 150 KB of RAM, no floating point), or any microcontroller with a C99 compiler.

You train with an API shaped like PyTorch, round to int8, int4 or ternary weights, and compile to a small file that a C99 runtime runs in whole numbers. Your laptop holds a twin of the device that gives the same bytes, so every question below is answered there, before anything is flashed.

```python
import waggle as wg
from waggle import nn, data, prove, fit

model = nn.Sequential(nn.Linear(35, 24), nn.ReLU(), nn.Linear(24, 10))
...                                                         # train it like a PyTorch model
small = wg.quant.calibrate(wg.quant.prepare(model, weights="int8"), loader)
program = wg.export.compile(small, example=x[:1], argmax=True)

print(wg.device.report(program, "ti84ce"))                  # fits? ms per run, from measured cycles
box = prove.Box.around(program, x[0], eps=2)                # every input within 2 steps of x[0]
print(prove.prove(program, box, prove.Class(7)).status)     # "proved", or "false" with the input that breaks it
best = fit.search(build, fit.grid(hidden=[(16,), (24,), (32,)], weights=["int8", "int4"]),
                  train=loader, test=(x, y), example=x[:1], epochs=6, fine=4,
                  budget=fit.Budget(ms=15)).best                # the most accurate model that runs in 15 ms
best.program.save_8xv("model.8xv", name="WGLMODEL")         # send it to the calculator
```

## Questions you can answer before you flash

| Question | How | What we measured |
|---|---|---|
| Will the device give the answers my laptop gives? | Nothing to do: the device proves at load that no sum can overflow, for any input, and refuses a file it can't prove | 17,790 of 17,790 accepted random programs gave Python's bytes on the emulated 24-bit eZ80 with the assembly kernels. Without the proof, 16% of the files that break it gave other bytes |
| Will it fit, and how fast is it? | `waggle report MODEL.wgl` | Cycles per operation measured on the emulated eZ80. On single operations it was not fitted to, the table is off by 4.6% on average |
| What does it do on inputs I never tried? | `waggle prove`, `prove.prove` | All 65,536 inputs of a thermostat model proved in 0.03 s. A digits model that is 90% accurate turned out to change its answer for one flipped pixel on 7 of 10 test digits |
| What is the best model for my chip and budget? | `fit.search` | Within the hand-picked digits model's 14.5 ms, the search found one 3 points more accurate on the test digits (0.8 on 3,000 held-out ones) and 8% faster, in 4 s |
| My chip isn't listed. | `waggle probe make`, then `waggle probe read` | A port is two functions and a constant. The same run checks every sample against the twin: 750 of 750 bit-exact on a laptop |
| It has to keep learning in the field. | `wgl_learn` on the device, `Interpreter.learn` on the laptop | The same learn memory in C and Python after every step of 10,000 random programs × 20 steps. A calculator learns a new handwriting, 0.458 → 0.712, and keeps the printed digits it was trained on, 0.937 → 0.913 |
| How should it learn so it doesn't forget? | `fit.learning` tries rates, mixes and passes on the twin, which learns the device's bytes, and keeps its word or says no | On 16 models it had never seen, it picked a setting for 5; on a new stream every one kept the printed digits within 3 points and learned the new hand between 1.4 points under and 2.2 over what it expected. For the other 11 it said no setting reaches both targets |

## What only Waggle does

Every part of Waggle exists somewhere. These four we searched for and did not find elsewhere ([what is new, and who did the rest first](docs/what-is-new.md)). "We know of no other" is the honest wording; a search can't prove absence.

1. **The device proves its own arithmetic.** `wgl_open` proves from the weights in the file that no sum can pass 22 bits for any input. It keeps that true through every learning step on the device: a step that would break it is not taken. *Accumulator bounds while training: [A2Q](https://arxiv.org/abs/2308.13504). The device checking them itself: not found.*
2. **Proofs about the bytes that ship, with a certificate.** `waggle prove` answers "what does the model do on every input in this set?" for the integer program the device runs, rounding included. It returns either a proof, with a certificate that a 30-line checker replays, or the input that breaks it. Float verifiers are unsound for quantized networks ([Henzinger et al.](https://arxiv.org/abs/2012.08185)); bit-precise verifiers exist as research tools ([Giacobbe et al.](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7480702/), [Huang et al.](https://arxiv.org/abs/2312.12679)). *One that verifies the runtime's own arithmetic, inside the toolchain that ships the file: not found.*
3. **Learning on the device that a laptop predicts byte for byte, with receipts.** The last LINEAR layers learn in whole numbers on the device. The twin gives the same learn memory after every step. The memory carries a receipt, a CRC chain of what it learned from, that `waggle learned` checks against a log. *Integer training on microcontrollers exists ([Tin-Tin](https://arxiv.org/abs/2504.09405), [TI](https://software-dl.ti.com/C2000/esd/mcu_ai/user_guide/integer_ondevice_training/overview.html), [PocketNN](https://arxiv.org/abs/2201.02863)); a byte-exact twin and receipts: not found.*
4. **A port check and a cost model in one run.** `waggle probe` writes a C project for any chip. It times one-operation programs and checks each output against the twin's CRC, so a chip gets a cost model only if its runtime is bit-exact. *Per-operation latency tables measured on the chip exist ([MicroNAS](https://arxiv.org/abs/2310.18384), [ChamNet](https://arxiv.org/abs/1812.08934)); the bit-exact check in the same run: not found.*

The budget search is not new: [MCUNet](https://arxiv.org/abs/2007.10319) and others search architectures for microcontrollers. What it adds is a table with no stand-ins. Accuracy is the twin's, which is the device's; time comes from measured cycles; bytes are counted in the file.

## What didn't work

We write a prediction with a probability before each experiment ([LAB.md](LAB.md)). Of 39 settled, 28 failed. Some that matter if you use Waggle:

- **The learning guard doesn't earn its place.** `wgl_learn_guarded` keeps a batch only if kept examples don't get worse. At the first learning rate, 0.05, learning cost the printed font 7 to 10 points and the guard refused nearly everything; a slack didn't help, because the loss comes early and is later partly won back (W-011, W-018, W-019). What worked was choosing the rate on the laptop: at 0.01 the twin showed the hand still learned (+20 to +25 points) and the print stayed within 2.3 points on four seeds, and the device learns those same bytes (W-029). At that rate the guard protects nothing and costs 17 points on the hand (W-030).
- **Accuracy hides fragility.** The 90%-accurate digits model keeps its answer under every single-pixel flip for only 29% of test digits (W-014). Prove before you trust.
- **The products are fast now; the bookkeeping isn't.** The eZ80 assembly made a multiply-add 5 to 15 times cheaper, but a LINEAR still spends about 100,000 cycles before its first product. Small models are mostly overhead (W-022).
- **The first eZ80 learning and loading code was slow.** A learning step cost 16,000 cycles per weight and the load-time proof 2,500 per int8 weight, 40 to 80 times more than predicted (W-006, W-007): 32-bit arithmetic that the 24-bit chip does in software. 24-bit sums, skipping products that are 0 and a CRC done in bytes made learning 8.4 times faster and opening 9 times faster, with the same bytes (W-023 to W-025). Learning is still about 5 times the cost of a forward pass; assembly for the update is the next card (W-026).
- **A laptop is a poor chip to probe:** its clock changes and its timer is coarse (W-017, W-020, W-021). The probe is for chips with a cycle counter.

## What it is like to use

- **PyTorch-shaped Python:** `Tensor` with autograd, `nn.Module`, `Linear`, `Conv2d`, `DepthwiseConv2d`, pooling, `Embedding`, `RNN`, `GRU`, `SelfAttention`, losses, `SGD`/`Adam`/`AdamW`, schedules, `DataLoader`. NumPy is the only dependency.
- **Quantization-aware training** to int8, int4 or ternary weights, mixed per layer.
- **A compiler** to a `.wgl` file: 17 integer operations, a memory plan, weights left in flash.
- **A C99 runtime** with no heap, no floating point, no recursion and no mutable globals.
  - Calls: `wgl_open`, `wgl_run`, `wgl_learn` and `wgl_learn_guarded`, plus `wgl_step`, which runs one operation at a time so a calculator UI stays responsive.
  - 43,841 bytes of code on the eZ80, with learning and the load-time proof.
  - The inner loops are assembly on the eZ80 and portable C everywhere else.
- **A command line:** `waggle info | check | run | report | pack | bench | learned | prove | probe`.

## Numbers

All measured, and each row says where. Training and Python numbers are from an Apple M3 Max (Python 3.12.5, NumPy 2.5.5). eZ80 numbers are from the emulated TI-84 Plus CE (CEmu, revision M, 48 MHz).

| | Result | Where |
|---|---|---|
| Digits (7×5), MLP, float → int8 / int4 | 0.903 → 0.903 / 0.867; 1,450 / 922-byte file; 59 bytes of RAM | `examples/01_digits.py` |
| Next letter, self-attention, int8 | 0.988 → 0.983 on its training text | `examples/02_next_letter.py` |
| Sine, GRU step program, int8 | mean squared error 0.0042 → 0.0050 | `examples/03_sine_gru.py` |
| Digits MLP (int4) on the eZ80 | 55.4 ms per run with portable C, 14.5 ms with the assembly kernels | `waggle report`, with the cycle table from `targets/ti84ce/measure.py` |
| eZ80 multiply-add, C → assembly | int8 663 → 128 cycles; int4 1,905 → 147; ternary 2,019 → 136 | single LINEAR programs, LAB W-009 |
| Same bytes on the eZ80 as in Python | 17,790 / 17,790 bounded random programs (assembly); 20,000 / 20,000 (C) | `tests/test_ez80.py` |
| Same learning in C and Python | 10,000 programs × 20 steps; receipts equal over 40,000 steps; 5,000 guarded calls | `tests/test_learn.py`, `test_receipts.py`, `test_guard.py` |
| Same learning on the eZ80 as in Python | 2,000 programs × 10 steps and 500 guarded calls, 0 differences; all 900 steps of example 04 | `tests/test_ez80_learn.py`, `experiments/ez80_learning_and_open.py` |
| One learning step on the eZ80, example 04 | 28 ms for the last layer, 115 ms for both layers (the whole 900-step stream in 124 s); was 209 ms and 966 ms before 24-bit arithmetic and skipping zero products | `experiments/ez80_learning_and_open.py`, LAB W-006, W-023, W-024 |
| Opening a file on the eZ80 (CRC and the proof) | 18 ms for 1 KB of int8 weights, 130 ms for 10 KB, 1.25 s for 100 KB; was 9 times slower with 32-bit arithmetic | the same, LAB W-007, W-008, W-023, W-025 |
| Learning a new handwriting on the device | 0.458 → 0.712 on the new hand (float SGD: 0.710); printed digits 0.937 → 0.913, at a learning rate chosen on the laptop | `examples/04_learning_on_device.py`, LAB W-029 |
| Integer learning against float SGD | never more than 1.2 points behind in 30 settings | `experiments/learning_int_vs_float.py` |
| Proving a property over every input of a 2-input int8 model | 65,536 inputs in 0.03 s | `examples/05_prove_a_thermostat.py` |
| Digits model, proved safe from any 1 / any 2 flipped pixels | 88 / 6 of 300 test digits | `experiments/prove_digits_flips.py` |
| Budget search, 21 digits candidates on the eZ80 | best 0.927 (0.912 held out) in 13.3 ms, against the hand-picked 0.897 (0.904) in 14.5 ms | `examples/06_fit_to_a_budget.py` |

Not measured yet: anything on a physical calculator, and any real microcontroller other than the emulated eZ80. The calculator program in `targets/ti84ce/demo` builds (45,523 bytes) but has not run on TI-OS.

## Install

```sh
git clone https://github.com/calelamb/waggle && cd waggle
pip install .            # the distribution is waggle-ml; you import waggle
waggle --help
python examples/01_digits.py
```

You need Python 3.11+, NumPy, and a C compiler (`cc`) for the C runtime. For the calculator you also need the [CE C toolchain](https://github.com/CE-Programming/toolchain) and [CEmu](https://github.com/CE-Programming/CEmu); see [targets/ti84ce](targets/ti84ce/README.md).

## In C

```c
#include "waggle.h"

wgl_model_t m;
static uint8_t memory[4096];
if (wgl_open(&m, model_bytes, model_size) != WGL_OK) return;   /* proves the arithmetic first */
wgl_start(&m, memory);                                           /* wgl_memory(&m) bytes */
memcpy(wgl_input(&m, 0), pixels, wgl_input_size(&m, 0));
wgl_run(&m);
const uint8_t *digit = wgl_output(&m, 0);
```

A new chip needs a C99 compiler and the memory `wgl_memory()` asks for; `waggle probe` then gives it a cost model. See [docs/c-runtime.md](docs/c-runtime.md) and [docs/new-chip.md](docs/new-chip.md).

## Documents

- [Getting started](docs/getting-started.md) · [Python API](docs/python-api.md) · [C runtime](docs/c-runtime.md) · [The .wgl format](docs/file-format.md)
- [Proofs](docs/proofs.md) · [Fitting to a budget](docs/fit.md) · [A new chip](docs/new-chip.md)
- [DESIGN.md](DESIGN.md): the contract between the parts · [LAB.md](LAB.md): predictions written before each experiment, and what happened · [PLAN.md](PLAN.md)
- [What is new, and who did the rest first](docs/what-is-new.md)

## Status

Version 0.1, December 2026.
- **Tested:** the Python side, the compiler, the C runtime, learning and the proofs are checked against each other on every change. The TI-84 Plus CE target is tested in a cycle-accurate emulator with a stub ROM (no TI code).
- **Next:** assembly for the learning update on the eZ80 (W-026), cutting the per-operation overhead, a real microcontroller through `waggle probe`, and a run on a physical calculator.

Waggle grew out of the [Pico lab](https://github.com/calelamb/Pico), which builds TI Copilot and CalcCode for the TI-84 Plus CE.

## License

MIT. See [LICENSE](LICENSE). Contributions welcome: [CONTRIBUTING.md](CONTRIBUTING.md).
