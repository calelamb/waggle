# Waggle on the TI-84 Plus CE (eZ80, 48 MHz, 24-bit `int`)

## Status

| What | State |
|---|---|
| Runtime (`runtime/*.c`, `-Oz -DWGL_SUM24`, inner loops of `runtime/ez80/`) | runs on the emulated processor (revision M) with a stub boot ROM, no TI code |
| Same bytes as Python | `tests/test_ez80.py`, `tests/test_ez80_kernels.py`; sums have to stay within 22 bits (DESIGN.md, section 10) |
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
| `harness/kernels_main.c` | the same, calling one kernel per case (`tests/test_ez80_kernels.py`) |
| `harness/check_ix.py` | refuses a build in which the compiler overwrote its frame pointer |
| `measure.py`, `shapes.py` | measures every operation and writes `waggle/devices/ti84ce.toml` |
| `demo/` | the program for the calculator |

The driver is `waggle/targets/ti84ce.py`. It builds with the eZ80 assembly of `runtime/ez80/` (`kernels="asm"`, the
default) or with the portable C (`kernels="c"`); `waggle.device.report(program)` answers without any of the tools.
