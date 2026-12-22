# The `.wgl` file format, version `WGL1`

A `.wgl` file holds one program: tensors, operations and weights. All numbers are whole numbers, and every number of more than one byte has the low byte first. Nothing is aligned.

The Python writer and reader are in `waggle/export/fileformat.py`, the checks in `waggle/export/checks.py` and `runtime/check.c`.

## Layout

| Part | Size in bytes |
|---|---|
| Header | 32 |
| Input tensor numbers, then output tensor numbers | 2 each |
| Tensors | 20 each |
| Operations | 24 each |
| Learn records | 12 each, as many as header byte 30 says (0 for a file that doesn't learn) |
| Weights | as the header says |

The parts follow each other without gaps. The file is at most 16,777,215 bytes, because the eZ80 addresses 24 bits.

### Header

| Offset | Bytes | Field |
|---|---|---|
| 0 | 4 | `WGL1` |
| 4 | 2 | number of tensors |
| 6 | 2 | number of operations |
| 8 | 4 | size of the arena |
| 12 | 4 | size of the state |
| 16 | 4 | where the weights start, counted from the start of the file |
| 20 | 4 | how many bytes of weights |
| 24 | 4 | CRC-32 (as in zlib) of everything after the header |
| 28 | 1 | number of inputs |
| 29 | 1 | number of outputs |
| 30 | 1 | `n_learn`: how many learn records, 0 to 8 |
| 31 | 1 | 0 |

### A learn record

A file compiled with `learn=` lets its last LINEAR operations learn on the device. One record per learning operation, in operation order:

| Bytes | Field |
|---|---|
| 2 | the operation (a LINEAR) |
| 2 | the exp table: a U8 `[256]` weights tensor for the last record, 0xFFFF for the others. `table[0]` must be more than 0 |
| 1, 1 | `w_mult` 1 to 255, `w_shift` 1 to 15: the step size for the weights |
| 1, 1 | `b_mult` 1 to 255, `b_shift` 1 to 15: the step size for the bias |
| 1, 1 | `back_mult` 1 to 255, `back_shift` 1 to 22: how the gradient is handed to the record before; both 0 in the first record |
| 2 | 0 |

The rules a file with learn records must keep, and the learning step itself, are in [DESIGN.md](../DESIGN.md), section 11. A broken rule is reason 13, `WGL_E_LEARN`; a byte 30 that doesn't match where the weights start is reason 4.

### A tensor

| Offset | Bytes | Field |
|---|---|---|
| 0 | 1 | dtype |
| 1 | 1 | kind: 0 arena, 1 weights, 2 state |
| 2 | 1 | number of dimensions, 1 to 4 |
| 3 | 1 | 0 |
| 4 | 4 × 2 | shape; unused dimensions are 1 |
| 12 | 4 | offset within the arena, the weights or the state |
| 16 | 4 | scale, float32; only for people, the runtime never reads it |

### An operation

| Offset | Bytes | Field |
|---|---|---|
| 0 | 1 | operation number |
| 1 | 1 | flags: 1 RELU, 2 WIDE, 4 CAUSAL |
| 2 | 1 | number of inputs |
| 3 | 1 | shift |
| 4 | 4 × 2 | inputs as tensor numbers, 0xFFFF for none |
| 12 | 2 | output tensor |
| 14 | 1 | mult |
| 15 | 1 | 0 |
| 16 | 4 × 2 | params, signed |

## Numbers

All formats are symmetric: real value = scale × stored number, with no zero point.

| dtype | Code | Stored |
|---|---|---|
| I8 | 0 | one byte, −127 to 127 |
| I16 | 1 | two bytes |
| I24 | 2 | three bytes |
| U8 | 3 | one byte: tokens, tables, results of ARGMAX |
| I4 | 4 | −7 to 7, two in a byte, the first in the low half |
| T2 | 5 | −1, 0, 1 as two bits (3, 0, 1), four in a byte, the first in the lowest bits |

In I4 and T2 every row (everything behind the first index) starts on a new byte. A tensor with one dimension is one row. The one spare code of each (−8 and −2) is decoded as it stands.

## From a sum back to 8 bits

`mult` is 1 to 255, `shift` is 1 to 30.

```
requant(a) = clamp((clip(a) * mult + (1 << (shift - 1))) >> shift, low, high)
clip(a)    = a limited to ±4,194,303 (2^22 - 1)
low, high  = -127, 127    with RELU: 0, 127    with WIDE: -32767, 32767 (the output is I16)
```

`>>` is an arithmetic shift: it rounds down, also for negative numbers. The exporter only writes programs whose sums stay within the limit, so `clip` is a second wall.

## Operations

Shapes are without a batch: the runtime runs one example at a time. `x` with two dimensions `[t, n]` means "for each row".

| Op | Number | Inputs | Result | Params |
|---|---|---|---|---|
| LINEAR | 1 | x I8 `[n]` or `[t,n]`, W `[out,n]` I8/I4/T2, optional b I24 `[out]` | `requant(b + W·x)` | |
| EMBED | 2 | ids U8 `[t]`, table I8 `[v,d]` | the picked rows, `[t,d]` | |
| EMBED_SUM | 3 | ids U8 `[t]`, table I8 `[v,d]` | `requant(sum of the rows)`, `[d]` | |
| LUT | 4 | x I8, table I8 `[256]` | `table[x + 128]` | |
| ADD | 5 | a I8, b I8 | `clamp((a*mult + b*p0 + (1 << (shift-1))) >> shift, low, high)` | p0: mult of b, 0 to 255 |
| MUL | 6 | a I8, b I8 | `requant(a*b)` | |
| CONCAT | 7 | 2 to 4 × I8 | joined along the last index | |
| CONV2D | 8 | x I8 `[h,w,c]`, W `[out,kh,kw,c]`, optional b I24 | `requant(b + sum)`; outside the picture counts as 0 | p0 stride, p1 padding |
| DWCONV2D | 9 | x I8 `[h,w,c]`, W `[c,kh,kw]`, optional b I24 | the same, each channel alone | p0 stride, p1 padding |
| MAXPOOL2D | 10 | x I8 `[h,w,c]` | largest of each square | p0 size, p1 stride |
| AVGPOOL2D | 11 | x I8 `[h,w,c]` | `requant(sum of each square)` | p0 size, p1 stride |
| MATMUL | 12 | a I8 `[m,k]`, b I8 `[n,k]` | `requant(a · b transposed)`, `[m,n]` | |
| SOFTMAX | 13 | x I8 `[n]` or `[m,n]`, e U8 `[256]` | see below | |
| WSUM | 14 | a I8 `[m,n]`, v I8 `[n,d]` | `requant(a · v)`, `[m,d]` | |
| ARGMAX | 15 | x I8 or I16 `[n]` or `[m,n]`, n ≤ 256 | the first largest, U8 `[1]` or `[m]` | |
| COPY | 16 | x | the same bytes in another place, also to and from the state | |
| REQUANT | 17 | x I8 or I16 | `requant(x)` | |

A window of size `k` with stride `s` and padding `p` over a side of length `n` has `(n + 2p − k) // s + 1` places.

**SOFTMAX**, per row: `top` is the largest value, `u = e[min(255, top − x)]`, `S` is the sum of `u`, and the result is `(u*127 + S/2) / S`, rounded down (all zeros if `S` is 0). With CAUSAL, row `i` counts only places 0 to `i` and the rest are 0.

**Flags and settings.** Operations that end in `requant` or ADD (LINEAR, EMBED_SUM, ADD, MUL, CONV2D, DWCONV2D, AVGPOOL2D, MATMUL, WSUM, REQUANT) may have no flag, RELU or WIDE, and need `mult` and `shift` in range. All others have `mult` and `shift` 0, and no flag except CAUSAL on SOFTMAX. Params that are not listed are 0.

**State.** A tensor of kind STATE keeps its value between two calls. A reset sets the state to 0. Operations run in order, so a state is read before it is written. A reshape needs no operation: two tensors share their place.

## What a reader must check

A file is refused, with the reason number, before anything runs. The names and numbers are listed in [the C runtime](c-runtime.md).

- The length, the magic, the CRC, and that the header's sizes add up.
- Every tensor: known dtype and kind, 1 to 4 sides of 1 to 65,535, inside its block.
- Every operation: known number, the right count of inputs, tensor numbers in range, settings in range, dtypes and shapes that fit.
- No operation writes into the weights.
- At most 65,535 numbers in one convolution window or average-pooling window.
- An output may not overlap an input, with one exception: LUT (its first input), REQUANT, ADD, MUL and COPY may work in place (same offset, output not wider).
- Inputs of the program are in the arena; outputs are in the arena or the state.
- **No sum can leave 22 bits, for any input** (reason 12). From the weights in the file, every LINEAR, convolution and EMBED_SUM gets a bound of |bias| + 128 · Σ|weights| per output, and MATMUL and WSUM one of k · 128 · 128 with k at most 255. A file where a bound passes 4,194,303 is refused, so a 24-bit machine and a 64-bit one can never disagree (DESIGN.md, section 10).
- Learn records, if any, keep the rules of DESIGN.md, section 11 (reason 13).

An id outside of its table is found while running (reason 10).
