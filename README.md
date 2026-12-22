<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="brand/logo-dark.svg">
    <img src="brand/logo.svg" alt="Waggle" width="360">
  </picture>
</p>

<p align="center"><b>Machine learning for very small computers.</b><br>
Train with an API that feels like PyTorch. Run in whole numbers on a 48 MHz graphing calculator,<br>
bit for bit the same as on your laptop. Keep learning on the device, and check what it learned.</p>

---

A honeybee has about a million neurons and still tells the hive where the flowers are. Waggle is for machines like that: a TI-84 Plus CE (eZ80, 48 MHz, 24-bit registers, about 150 KB of RAM, no floating point), or any microcontroller with a C99 compiler.

```python
import waggle as wg
from waggle import nn, data

model = nn.Sequential(nn.Linear(35, 64), nn.ReLU(), nn.Linear(64, 10))
...                                                     # train it like a PyTorch model
small = wg.quant.calibrate(wg.quant.prepare(model, weights="int8"), loader)
program = wg.export.compile(small, example=x[:1],
                            learn=wg.export.Learn(["0", "2"], lr=0.05))   # these layers keep learning on the device
print(wg.device.report(program, "ti84ce"))              # fits? how many ms per run? (measured cycles)
program.save_8xv("model.8xv", name="WGLMODEL")          # send it to the calculator
```

## What only Waggle does

We searched for each of these and did not find them elsewhere ([what is new, and who did the rest first](docs/what-is-new.md)). "We know of no other" is the honest wording; a search can't prove absence.

1. **The device proves its own arithmetic.** When `wgl_open` loads a model it proves, from the weights in the file, that no sum can pass 22 bits **for any input**. A file it can't prove is refused. So a 24-bit calculator and a 64-bit laptop can never disagree: on the emulated eZ80, 20,000 of 20,000 accepted random programs gave the same bytes as Python. Without the proof, 16% of the programs that break the bound gave different bytes. *(Accumulator bounds while training: [A2Q](https://arxiv.org/abs/2308.13504). The device checking them itself, at load and at every learning step: not found.)*
2. **It keeps learning on the device, and the proof stays true.** The last LINEAR layers train on the calculator in whole numbers (`wgl_learn`). An update that would break the bound is not taken. *(Integer training on microcontrollers exists: [Tin-Tin](https://arxiv.org/abs/2504.09405), [TI's on-device training](https://software-dl.ti.com/C2000/esd/mcu_ai/user_guide/integer_ondevice_training/overview.html), [PocketNN](https://arxiv.org/abs/2201.02863).)*
3. **A twin on your laptop predicts every learning step byte for byte.** `wg.interp.Interpreter(program).learn(y)` does exactly what `wgl_learn` will do. 10,000 random learning programs × 20 steps: the same learn memory in C and Python after every step. You can know what a calculator will have learned before you give it the data.
4. **Learning you can check.** Every learn memory carries a receipt of what it learned from. Pull it off the calculator, and `waggle learned` verifies it against a log byte for byte. Guarded learning keeps a batch only if the device still gets its kept examples right, so **learning never makes it worse on what it keeps**. *(DESIGN.md section 13.)*

## What it is like to use

- **PyTorch-shaped Python:** `Tensor` with autograd, `nn.Module`, `Linear`, `Conv2d`, `DepthwiseConv2d`, pooling, `Embedding`, `RNN`, `GRU`, `SelfAttention`, losses, `SGD`/`Adam`/`AdamW`, schedules, `DataLoader`. NumPy is the only dependency.
- **Quantization-aware training** to int8, int4 or ternary (2-bit) weights, mixed per layer.
- **A compiler** to a `.wgl` file: 17 integer operations, a memory plan, weights left in flash.
- **A C99 runtime** with no heap, no floating point, no recursion and no globals: `wgl_open`, `wgl_run`, `wgl_step` (one operation at a time, so a calculator UI stays responsive), `wgl_learn`. About 27 KB of code on the eZ80.
- **It knows the machine:** cycles per operation measured on the emulated eZ80, so `waggle report` says how long a model takes before you send it. On the digits model it predicted 2,659,842 cycles; the emulator took 2,660,621.
- **A command line:** `waggle info | check | run | report | pack | bench | learned`.

## Numbers

All measured; each says on what.

| | Result | Measured on |
|---|---|---|
| Digits (7×5), MLP, float → int8 / int4 | 0.903 → 0.903 / 0.867 accuracy; 1,450 / 922-byte file; 59 bytes of RAM | Apple M3 Max, `examples/01_digits.py` |
| Next letter, self-attention, int8 | 0.988 → 0.983 on its training text | same, `examples/02_next_letter.py` |
| Sine, GRU step program, int8 | mean squared error 0.0042 → 0.0050 | same, `examples/03_sine_gru.py` |
| Learning a new handwriting on the device (both layers, 200 digits × 3, with rehearsal) | 0.458 → 0.772 on the new hand (float SGD: 0.790); printed digits 0.937 → 0.853 | same, `examples/04_learning_on_device.py` |
| Integer learning vs float SGD, same head, same features, same order | never more than 1.2 points behind in 30 settings (rates 0.002 to 0.05, 1 to 10 passes, 2 seeds) | `experiments/learning_int_vs_float.py` |
| Same bytes on the eZ80 as in Python | 20,000 / 20,000 random programs | emulated TI-84 Plus CE (CEmu, revision M), `tests/test_ez80.py` |
| Same learning in C and Python | 10,000 programs × 20 steps | Apple M3 Max, `tests/test_learn.py` |
| Digits MLP (int4) on the eZ80 | 55 ms per run (portable C kernels) | emulated eZ80 at 48 MHz |

Not measured yet: anything on a physical calculator. The calculator program in `targets/ti84ce/demo` builds but has not run on TI-OS.

## Install

```sh
git clone https://github.com/calelamb/waggle && cd waggle
pip install .            # the distribution is waggle-ml; you import waggle
waggle --help
python examples/01_digits.py
```

Python 3.11+, NumPy, and a C compiler (`cc`) for the C runtime. For the calculator: the [CE C toolchain](https://github.com/CE-Programming/toolchain) and [CEmu](https://github.com/CE-Programming/CEmu) (see [targets/ti84ce](targets/ti84ce/README.md)).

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

Porting to a new machine needs a C99 compiler and the memory `wgl_memory()` asks for. See [docs/c-runtime.md](docs/c-runtime.md).

## Documents

- [Getting started](docs/getting-started.md) · [Python API](docs/python-api.md) · [C runtime](docs/c-runtime.md) · [The .wgl format](docs/file-format.md)
- [DESIGN.md](DESIGN.md): the contract between the parts · [LAB.md](LAB.md): predictions written before each experiment, and what happened · [PLAN.md](PLAN.md)
- [What is new, and who did the rest first](docs/what-is-new.md)

## Status

Version 0.1, December 2026. The Python side, the compiler, the C runtime and learning are tested against each other on every change. The TI-84 Plus CE target is tested in a cycle-accurate emulator with a stub ROM (no TI code). Roadmap: faster eZ80 kernels, more machines (Cortex-M0, Game Boy), an importer from PyTorch, and learning deeper than the last LINEAR layers.

Waggle grew out of the [Pico lab](https://github.com/calelamb/Pico), which builds TI Copilot and CalcCode for the TI-84 Plus CE.

## License

MIT. See [LICENSE](LICENSE). Contributions welcome: [CONTRIBUTING.md](CONTRIBUTING.md).
