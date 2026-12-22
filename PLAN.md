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
