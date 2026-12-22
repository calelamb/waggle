# Waggle 0.1: the plan

*22 December 2026. The goal: a framework that feels like PyTorch on the computer and runs, and keeps learning, in whole numbers on a 48 MHz calculator. Released as open source.*

`DESIGN.md` is the contract. This page says who builds what, in which order, and when a part counts as done.

## Where we start

Seeded from the Pico lab (`Pico/framework`, 22 Dec 2026): autograd, layers, optimizers, fake quantization to int8/int4/ternary, the compiler to `.wgl`, the integer interpreter and the portable C99 runtime. 134 tests pass on macOS. Nothing has run on an eZ80 yet.

## Workstreams

Each workstream owns its files. Nobody edits a file another stream owns; a needed change is reported instead.

| | Stream | Owns | Done when |
|---|---|---|---|
| A | **Promise and learning** (DESIGN 10, 11) | `runtime/*.c *.h`, `runtime/host.py`, `waggle/interp.py`, `waggle/export/*` except `ti.py`, new `waggle/learn.py`, their tests | `WGL_E_RANGE` and the learn API in C and Python; random learnable programs give the same learn block and outputs in C and Python after every step; all older tests pass |
| B | **TI-84 Plus CE** (DESIGN 8, 12) | `targets/ti84ce/**`, `waggle/device.py`, `waggle/devices/**`, `waggle/export/ti.py`, their tests | random programs give the same bytes on the emulated eZ80 as in Python; cycles per operation measured and fitted into `devices/ti84ce.toml`; `wg.device.report`; `.8xv` writer; a calculator program that builds |
| C | **Packaging, command line, examples, CI** | `pyproject.toml`, `waggle/cli.py`, `waggle/__main__.py`, `Makefile`, `LICENSE`, `CONTRIBUTING.md`, `.github/**`, `examples/**`, `docs/getting-started.md`, `docs/python-api.md`, `docs/c-runtime.md`, `docs/file-format.md` | `pip install .` in a clean venv gives a working `waggle` command and C runtime; examples run in under 30 s each and are tested; CI file for Linux and macOS |
| — | **Integration** (lead) | `DESIGN.md`, `README.md`, `PLAN.md`, `LAB.md`, `waggle/__init__.py` | streams merged, on-device learning run on the emulated eZ80, review done, published |

Order after the streams: merge A, B, C → learning on the emulated eZ80 (bytes and cycles) → the on-device learning example → review → README with measured numbers → publish.

## Not in 0.1

eZ80 assembly kernels (the C kernels come first, and they are the reference), more machines (Cortex-M0, Game Boy), an importer from PyTorch, programs with learned decisions (the Pico lab's Waggle language), learning deeper than the last LINEAR layers. They are on the roadmap in `DESIGN.md`.

## Rules for every stream

- Predictions go in `LAB.md` before an experiment runs, and are never edited afterward.
- Tests use `unittest`, run with `python -m unittest discover -s tests` from the repo root.
- The C runtime stays C99, no heap, no floating point, no recursion, no globals that change. Strict flags: `-std=c99 -Wall -Wextra -Werror -pedantic`.
- Never commit the CE toolchain, the emulator or any ROM.
- Never touch a physical calculator from these streams: another session uses it.

## Second wave: powers no other tiny-ML toolchain gives (DESIGN 14-16)

What an engineer asks, and where Waggle answers:

| Question | Answer |
|---|---|
| Will it fit, and how fast is it? | `waggle report`: cycles measured on the device's processor (section 8) |
| Will the device give the answers my laptop gives? | Yes, byte for byte, proved at load time (section 10) |
| What will it do on inputs I never tested? | `waggle prove`: a proof or a counterexample, with a certificate (section 14) |
| What's the best model for my chip and budget? | `fit.search`: exact accuracy, measured time, counted bytes (section 15) |
| My chip isn't listed. | `waggle probe`: port check and cost model in one run (section 16) |
| It has to adapt in the field. | On-device learning with receipts and a guard (sections 11, 13) |

| Stream | Builds | Owns (new files only, unless listed) |
|---|---|---|
| F | proofs (section 14) | `waggle/prove/`, `tests/test_prove*.py`, `examples/05_prove_a_thermostat.py`, `docs/proofs.md` |
| G | the budget search (section 15) | `waggle/fit.py`, `tests/test_fit.py`, `examples/06_fit_to_a_budget.py`, `docs/fit.md` |
| H | the probe for any chip (section 16) | `waggle/probe/`, `tests/test_probe.py`, `docs/new-chip.md`; changes `waggle/device.py` (load by path, `file_bytes`); moves the shape sampler into `waggle/probe/shapes.py` and leaves `targets/ti84ce/shapes.py` as a re-export |

No stream edits `waggle/cli.py`, `waggle/__init__.py`, `waggle/interp.py`, `tests/test_examples.py`, `README.md`, `DESIGN.md`, `LAB.md` or `PLAN.md`; integration wires the commands and exports and records the results.

## Where 0.1 ended

All streams (A to I) are merged; a review of everything after the first wave found one false proof (two packed views of the same bytes) and four smaller faults, all fixed with tests. Learning runs on the emulated eZ80 and gives the twin's bytes, but slowly (LAB.md, W-006 to W-008).

Since then: 24-bit sums, skipping zero products and a CRC in bytes made learning 8.4 times faster and opening 9 times faster on the eZ80 (W-023 to W-025).

Learning on the device: the learning rate, not a guard, is what keeps a model from forgetting (W-029). `fit.learning` now keeps its word or says no: on 16 fresh models it picked 5 settings and every one kept both targets on a new stream; for 11 it said no setting reaches them (W-031 to W-040). Next for learning: change the model or the rule, not the setting (W-041, W-042).

Next, in order: assembly for the learning update (W-026); the rest of `wgl_open` for files that learn (now its largest part); the per-operation overhead on the eZ80 (W-022); a real microcontroller through `waggle probe`; a run on a physical calculator.
