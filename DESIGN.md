# Waggle: the design

*Waggle is a machine learning framework for very small computers. You train in Python on a big machine, with an interface that feels like PyTorch, and get a model that runs in whole numbers on a calculator, bit for bit the same as in your tests.*

This page is the contract between the parts. Whoever builds one part may rely on what is written here. Something here is wrong or missing? Change this page first, then the code.

## 1. What makes it different

1. **What you test is what runs.** The integer interpreter in Python, the C runtime on a computer and the C runtime on the calculator give the same bytes. Tests compare them.
2. **It knows the machine.** `waggle.device` says before you train whether a model fits into memory and how long one step takes.
3. **Nothing hidden.** The runtime is C99 without heap, without floating point and without recursion. Weights stay in flash. The exporter plans the memory.
4. **Small enough to read in an evening.**

Honest limits: a number is called *measured* only if somebody ran it, and the page says on what. Everything else is an estimate and is called so.

## 2. Layout

```
framework/
  DESIGN.md  README.md  LICENSE  CONTRIBUTING.md  pyproject.toml
  waggle/                 the Python package, needs only NumPy
    tensor.py functional.py          autograd
    nn/                              Module, layers, losses
    optim/                           SGD, Adam, AdamW, schedules, Mezo (forward only)
    data.py                          Dataset, DataLoader, small generated sets
    quant/                           fake quantization, observers, integer formats
    export/                          graph, memory plan, .wgl writer and reader, TI file
    interp.py                        the integer interpreter: the reference for the C runtime
    device.py  devices/*.toml        memory and speed of each machine
    cli.py                           the command `waggle`
  runtime/                the C runtime
    waggle.h waggle.c kernels.c      portable C99
    ez80/*.s                         fast kernels for the eZ80
    host.py                          builds and calls the runtime from Python (ctypes)
    ti84ce/                          the runtime as a calculator program
  examples/  docs/  brand/  tests/
```

Tests use `unittest` from the standard library, one file per module, run with `python -m unittest discover -s tests` inside `framework/`.

## 3. The Python side

```python
import waggle as wg
from waggle import nn, optim

model = nn.Sequential(nn.Linear(35, 24), nn.ReLU(), nn.Linear(24, 10))
opt = optim.Adam(model.parameters(), lr=1e-2)
for x, y in loader:
    loss = nn.functional.cross_entropy(model(x), y)
    opt.zero_grad(); loss.backward(); opt.step()

small = wg.quant.prepare(model, weights="int4")       # fake quantization while training goes on
...                                                   # a few more epochs
wg.quant.calibrate(small, loader)
program = wg.export.compile(small, example=x[:1])     # a graph in whole numbers
print(wg.device.report(program, "ti84ce"))            # memory, flash, time for one run
program.save("digits.wgl"); program.save_8xv("digits.8xv", name="DIGITS")
y = wg.interp.run(program, x[0])                      # what the calculator will say
```

- `Tensor(data, requires_grad=False)`: float32 NumPy inside. `.backward()`, `.grad`, `.item()`, `.numpy()`, `.detach()`, `with wg.no_grad():`. Operators with broadcasting; `reshape transpose sum mean max exp log tanh sigmoid relu matmul` and indexing. `wg.manual_seed(n)`.
- `nn.Module`: `parameters() named_parameters() modules() children() train() eval() state_dict() load_state_dict() __call__ forward`, `wg.save / wg.load` (`.npz`).
- Layers: `Linear Embedding EmbeddingSum Conv2d DepthwiseConv2d MaxPool2d AvgPool2d Flatten ReLU Tanh Sigmoid GELU HardTanh Dropout Sequential RNN GRU SelfAttention`. Images are `[batch, height, width, channels]`, because that is how the runtime reads them.
- Losses: `cross_entropy mse_loss bce_with_logits`.
- Every layer that can be exported has a row in the table of section 5. The others say so in one sentence when somebody tries.

## 4. Whole numbers

All of it is symmetric: real value = scale × stored number, no zero points.

| dtype | Number | Stored |
|---|---|---|
| I8 | 0 | one byte, −127 to 127 |
| I16 | 1 | two bytes, low byte first |
| I24 | 2 | three bytes, low byte first (the eZ80's own size) |
| U8 | 3 | one byte: tokens, tables, results of ARGMAX |
| I4 | 4 | −7 to 7, two in a byte, first one in the low half. Each row starts on a new byte |
| T2 | 5 | −1, 0, 1 as two bits (3, 0, 1), four in a byte, first one lowest. Each row starts on a new byte |

A *row* is everything behind the first index of a weight.

**Sums** are 24-bit. The exporter proves for every output that `sum(|w| · 127) + |bias|` (with the real range of the input, if it is known to be smaller) stays within ±4,194,303 = 2^22 − 1. If not, it stops with a clear message; it never wraps in silence.

**Back to 8 bits** (`mult` 1 to 255, `shift` 1 to 30):

```
requant(a) = clamp((a * mult + (1 << (shift - 1))) >> shift, low, high)       >> rounds down, also for negative numbers
low, high  = -127, 127    with flag RELU: 0, 127    with flag WIDE: -32767, 32767 (the output is I16)
```

The exporter picks the largest `mult` that fits, so the scale is off by less than 0.4%.

## 5. The operations

Shapes without the batch: the runtime runs one example at a time. `x` with two dimensions `[t, n]` means: for each row.

| Op | Number | Inputs | Does | Params |
|---|---|---|---|---|
| LINEAR | 1 | x I8 `[n]` or `[t,n]`, W `[out,n]` I8/I4/T2, b I24 `[out]` | `requant(b + W·x)` | |
| EMBED | 2 | ids U8 `[t]`, table I8 `[v,d]` | copies rows, `[t,d]` | |
| EMBED_SUM | 3 | ids U8 `[t]`, table I8 `[v,d]` | `requant(sum of rows)`, `[d]` | |
| LUT | 4 | x I8, table I8 `[256]` | `table[x + 128]`: any function of one number | |
| ADD | 5 | a I8, b I8 | `clamp((a*mult + b*p0 + round) >> shift)` | p0 = mult of b, 0 to 255 |
| MUL | 6 | a I8, b I8 | `requant(a*b)` | |
| CONCAT | 7 | 2 to 4 × I8 | joins along the last index | |
| CONV2D | 8 | x I8 `[h,w,c]`, W `[out,kh,kw,c]`, b I24 | `requant(b + sum)`, 0 outside the picture | p0 stride, p1 pad |
| DWCONV2D | 9 | x I8 `[h,w,c]`, W `[c,kh,kw]`, b I24 | the same, each channel alone | p0 stride, p1 pad |
| MAXPOOL2D | 10 | x I8 `[h,w,c]` | | p0 size, p1 stride |
| AVGPOOL2D | 11 | x I8 `[h,w,c]` | `requant(sum)` | p0 size, p1 stride |
| MATMUL | 12 | a I8 `[m,k]`, b I8 `[n,k]` | `requant(a · b transposed)`, `[m,n]` | |
| SOFTMAX | 13 | x I8 `[m,n]`, e U8 `[256]` | per row, `top` = largest: `u = e[min(255, top - x)]`; result `(u*127 + S/2) / S`, S = sum of u, rounded down. Flag CAUSAL: in row i only places 0 to i count, the rest are 0 | |
| WSUM | 14 | a I8 `[m,n]`, v I8 `[n,d]` | `requant(a · v)`, `[m,d]` | |
| ARGMAX | 15 | x I8 or I16 `[n]` or `[m,n]` | the first largest, U8 | |
| COPY | 16 | x | the same bytes to another place, also to and from the state | |
| REQUANT | 17 | x I8 or I16 | `requant(x)` | |

Flags: 1 = RELU, 2 = WIDE, 4 = CAUSAL. A reshape needs no operation: two tensors share their place.

**State.** Recurrent models keep tensors of kind STATE between two calls. `reset` sets them to 0. Operations run in order, so a state is read before it is written.

## 6. The file, `.wgl`

All numbers with the low byte first.

| Bytes | Header (32) |
|---|---|
| 4 | `WGL1` |
| 2, 2 | how many tensors, how many operations |
| 4, 4 | size of the arena, size of the state |
| 4, 4 | where the weights start, counted from the start of the file; how many bytes |
| 4 | CRC-32 (as in zlib) of everything after the header |
| 1, 1, 2 | how many inputs, how many outputs, 0 |

Then the inputs and outputs as tensor numbers (2 bytes each), the tensors, the operations, the weights.

| Bytes | A tensor (20) |
|---|---|
| 1, 1, 1, 1 | dtype, kind (0 arena, 1 weights, 2 state), how many dimensions (1 to 4), 0 |
| 4 × 2 | shape, unused ones are 1 |
| 4 | where it starts in its arena, weights or state |
| 4 | scale as float32. Only for people; the runtime never reads it |

| Bytes | An operation (24) |
|---|---|
| 1, 1, 1, 1 | number, flags, how many inputs, shift |
| 4 × 2 | inputs as tensor numbers, 0xFFFF = none |
| 2 | output |
| 1, 1 | mult, 0 |
| 4 × 2 | params, signed |

The reader checks everything before it runs anything: magic, CRC, every number in range, every tensor inside its block, dtypes and shapes that fit the operation. A damaged file is refused with a reason. It can never read or write outside.

## 7. The C side

```c
wgl_model_t m;                                         /* about 40 bytes. The file stays where it is, for example in flash */
uint8_t  wgl_open(wgl_model_t *m, const uint8_t *file, uint32_t size);       /* 0, or a WGL_ reason. Checks the whole file */
uint32_t wgl_memory(const wgl_model_t *m);             /* bytes of arena plus state that the caller has to provide */
void     wgl_start(wgl_model_t *m, uint8_t *memory);   /* clears the state */
void    *wgl_input(const wgl_model_t *m, uint8_t i);  const void *wgl_output(const wgl_model_t *m, uint8_t i);
uint8_t  wgl_run(wgl_model_t *m);
bool     wgl_step(wgl_model_t *m);                     /* one operation. false: finished. For programs that must stay responsive */
```

The kernels have a portable version in `kernels.c`. `runtime/ez80/` replaces the ones that matter with assembly, chosen when compiling. Both give the same bytes.

## 8. The machine model

`waggle/devices/ti84ce.toml`: free RAM, flash, clock, largest file, and for each operation `cycles = a + b · outputs + c · multiplications`, by dtype. The numbers come from the emulated processor (`runtime/ti84ce/bench`), and the file says when and how they were measured. `wg.device.report` prints a table and says what doesn't fit. Without measured numbers it says "estimate".

## 9. Later

Training on the device itself (last layer, then forward-only), more machines (Cortex-M0, Game Boy, TI-83), mixture of experts from flash, an export from PyTorch, MLX as a faster engine for training.
