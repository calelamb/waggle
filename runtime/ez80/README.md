# The inner loops in eZ80 assembly

For the TI-84 Plus CE and other eZ80 builds with `-DWGL_SUM24`. Every function gives the same bytes as the C of
`../kernels.c`, which stays the reference.

| File | Functions |
|---|---|
| `dot.s` | `wgl_dot_i8`, `wgl_dot_i4`, `wgl_dot_t2` |
| `step.s` | `wgl_dot_step` (gathers 32 activations at a time and calls the dot product) |
| `requant.s` | `wgl_requant`, `wgl_requant_row` |
| `kernels.c` | `../kernels.c` with the C of the functions above renamed out of the way |

## Using them

Compile `ez80/kernels.c` **instead of** `kernels.c`, and assemble and link every `.s` file here (GNU `as`,
`-march=ez80+full`). `ez80/kernels.c` defines each replaced name as `<name>_portable` and then includes
`../kernels.c`: the portable functions are still compiled, nothing calls them, the linker drops them, and the
assembly takes the real names. It needs no compiler flags, so it works in the CE C makefile (see
`targets/ti84ce/demo/makefile`). Do not define `WGL_EZ80`, which would leave out all the C. To replace another
function, add its `#define` here.

The emulator driver does this by default: `ti84ce.build(kernels="asm")`, or `"c"` for the portable build.

## Calling convention (ez80-clang, CE toolchain v15.0, ADL mode)

Arguments are on the stack, one 3-byte slot each (also for `uint8_t`), the first at `(sp+3)` on entry. An `int24`
comes back in `HL`, an `int32` with its top byte in `E`. A function has to keep `IX` and `SP`; `AF`, `BC`, `DE`,
`HL` and `IY` are free. The argument slots belong to the callee. No shadow registers are used and interrupts stay
as they are.

## Speed

Cycles per multiply-add inside one long row (the difference between a 1024 x 16 and a 256 x 32 LINEAR), emulated
revision M hardware, weights in flash, code in program RAM:

| | C | assembly | |
|---|---|---|---|
| int8, activations of both signs | 663 | 128 | 5.2x |
| int8, activations >= 0 | 663 | 116 | 5.7x |
| int4 | 1,905 | 147 | 13x |
| ternary | 2,019 | 136 | 15x |

A whole model gains less, because the C around the kernels costs the same as before: about 7,000 cycles for each
LINEAR output, and far more for each window of a convolution. Per operation: `../../waggle/devices/ti84ce.toml`.

Where the int8 cycles go: `MLT` is unsigned, so each product is made of two magnitudes and added or subtracted by
sign. About 76 cycles when both numbers are positive, about 120 otherwise, plus the loop and the flash reads.

## Limits and tests

`n` must be below 2^16; the runtime never asks for more (one operation sums at most 65,535 terms). The build needs `-DWGL_SUM24`, and `kernels.c` stops with an error without it, because the assembly returns 24-bit sums. `tests/test_ez80_kernels.py` calls each function on
the emulator against a model in Python; `tests/test_ez80.py` compares whole programs.
