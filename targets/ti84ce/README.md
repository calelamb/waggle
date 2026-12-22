# Waggle on the TI-84 Plus CE (eZ80, 48 MHz, 24-bit `int`)

## Status

| What | State |
|---|---|
| Runtime (`runtime/*.c`, `-Oz -DWGL_SUM24`, inner loops of `runtime/ez80/`) | runs on the emulated processor (revision M) with a stub boot ROM, no TI code |
| Same bytes as Python | `tests/test_ez80.py`, `tests/test_ez80_kernels.py`; sums have to stay within 22 bits (DESIGN.md, section 10) |
| On-device learning | the same learn memory as Python after every step, guarded calls included (`tests/test_ez80_learn.py`) |
| Cost of learning and of `wgl_open` | measured by `experiments/ez80_learning_and_open.py`: both are far slower than a forward pass |
| Cycles per operation | measured on the emulator, in `waggle/devices/ti84ce.toml`; a floor: the screen's memory traffic is not modelled |
| Calculator program (`demo/`) | builds; never run on TI-OS |
| A real calculator | nothing has been run on one |

## Tools (not in the repository)

    export WAGGLE_CEDEV=/path/to/CEdev                               # the CE C/C++ toolchain
    export WAGGLE_CEMU=/path/to/CEmu/tests/autotester/cemu-headless  # make -C tests/autotester cemu-headless

Without them the tests that need them are skipped.

## Files

| File | What |
|---|---|
| `harness/boot.s`, `link.ld`, `main.c` | bare metal: runs a list of models placed in flash, leaves bytes and cycles in RAM |
| `harness/open_main.c` | the same, timing `wgl_open`, its CRC-32 and its range proof |
| `harness/kernels_main.c` | the same, calling one kernel per case (`tests/test_ez80_kernels.py`) |
| `harness/check_ix.py` | refuses a build in which the compiler overwrote its frame pointer |
| `measure.py`, `shapes.py` | measures every operation and writes `waggle/devices/ti84ce.toml` |
| `demo/` | the program for the calculator |

The driver is `waggle/targets/ti84ce.py`. It builds with the eZ80 assembly of `runtime/ez80/` (`kernels="asm"`, the
default) or with the portable C (`kernels="c"`); `waggle.device.report(program)` answers without any of the tools.

## Learning

`ti84ce.learn` and `ti84ce.learn_guarded` run `wgl_learn` and `wgl_learn_guarded` on the emulated processor. In the
harness, the model's memory, the learn memory (3 bytes per trainable weight) and, for guarded calls, a spare of the
same size share the 153,600 bytes of LCD RAM, and the learn memory that comes back has to fit 57,304 bytes of
results. On a calculator under TI-OS a saved block is one AppVar, at most 65,505 bytes, and a CE program has 60,690
bytes of heap and bss beside the screen's memory.
