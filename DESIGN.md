# Waggle: the design

*Waggle is a machine learning framework for very small computers. You train in Python on a big machine, with an interface that feels like PyTorch, and get a model that runs in whole numbers on a calculator, bit for bit the same as in your tests.*

This page is the contract between the parts. Whoever builds one part may rely on what is written here. Something here is wrong or missing? Change this page first, then the code.

## 1. What makes it different

1. **What you test is what runs.** The integer interpreter in Python, the C runtime on a computer and the C runtime on the calculator give the same bytes. Tests compare them.
2. **Every file the runtime accepts gives the same bytes on every machine.** The runtime proves, from the file alone, that no sum can pass 22 bits, whatever the inputs. So a 24-bit processor and a 64-bit one can't disagree (section 10).
3. **It keeps learning on the device, and the promise still holds.** The last layers of a model can be trained on the calculator itself, in whole numbers, bit for bit the same as the Python twin on your computer. A learning step that would break promise 2 is not taken (section 11).
4. **It knows the machine.** `waggle.device` says before you train whether a model fits into memory and how long one step takes, from cycles measured on the emulated processor.
5. **Nothing hidden.** The runtime is C99 without heap, without floating point and without recursion. Weights stay in flash. The exporter plans the memory.
6. **Small enough to read in an evening.**

7. **Learning you can check.** Every learn memory carries a receipt of what it learned from, so a laptop can replay a log and verify a calculator's weights byte for byte; and guarded learning keeps a batch only if the device still gets its kept examples right (section 13).

Honest limits: a number is called *measured* only if somebody ran it, and the page says on what. Everything else is an estimate and is called so. `docs/what-is-new.md` lists who did each idea before us.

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
| 1, 1, 1, 1 | how many inputs, how many outputs, `n_learn` (section 11; 0 for a file without learning), 0 |

Then the inputs and outputs as tensor numbers (2 bytes each), the tensors, the operations, the learn records (12 bytes each, section 11), the weights.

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

`waggle/devices/ti84ce.toml`: clock, RAM a program can use, largest AppVar, and for each operation and weight dtype `cycles ≈ a + b · outputs + c · terms + d · calls` (calls: window rows and softmax rows), with the fit error. The numbers come from the emulated processor (`targets/ti84ce/measure.py` regenerates them), and the file says when and how they were measured, and where each limit comes from. `wg.device.report(program)` (or `waggle report model.wgl`) prints a table per operation and says what doesn't fit; `waggle bench model.wgl` runs the model on the emulated eZ80 and prints the cycles it took. Without measured numbers a device says "estimate".

## 9. Roadmap

Training deeper than the last LINEAR layers (convolutions, forward-only rules such as Mezo), more machines (Cortex-M0, Game Boy, TI-83), mixture of experts from flash, an export from PyTorch, MLX as a faster engine for training.

## 10. Promise: the same bytes on every machine

`wgl_open` refuses a file with `WGL_E_RANGE` (12) unless every sum that any operation can form, for **any** input bytes, stays within ±(2^22 − 1) = ±4,194,303. The bound uses the weights in the file and 128 for every I8 activation (a caller may write −128):

| Op | Bound that must hold, per output |
|---|---|
| LINEAR | `|b[o]| + 128 · Σ_i |W[o,i]|` |
| CONV2D | `|b[o]| + 128 · Σ_{kh,kw,c} |W[o,kh,kw,c]|` |
| DWCONV2D | `|b[c]| + 128 · Σ_{kh,kw} |W[c,kh,kw]|` |
| EMBED_SUM | `t · max |table|` |
| AVGPOOL2D | `size · size · 128` |
| MATMUL, WSUM | `k · 128 · 128`, k = the length of the sum (so k ≤ 255: 256 · 128 · 128 is 2^22, one past the limit) |

ADD, MUL, LUT, SOFTMAX, REQUANT and the rest can't come near the limit. The weights, biases and embedding table of a bounded operation must be tensors of kind weights; otherwise nothing can be proved and the file is refused with `WGL_E_RANGE`. The Python check (`waggle.export.validate`) uses the same function, and the exporter uses it too: it never writes a file the runtime would refuse (it makes int8 weights coarser where needed, as before, and stops with a message for int4 and ternary). The clamp to 22 bits in `wgl_requant` stays as a second wall but no accepted file reaches it.

## 11. Learning on the device

A program may name up to 8 LINEAR operations as **trainable**. They must form the end of the network: the last one's output is the logits (the program output, or ARGMAX's input), and each one's input is the previous one's output (only the RELU flag in between). A trainable LINEAR has I8 weights `[out, n]`, a 1-D I8 input `[n]` and an I24 bias. The exporter makes them so.

**In the file.** Header bytes 30 and 31 were 0. Byte 30 is now `n_learn` (0 to 8; 0 is an ordinary file, so every older file stays valid), byte 31 stays 0. The learn records sit between the operations and the weights, 12 bytes each, in operation order:

| Bytes | A learn record (12) |
|---|---|
| 2 | the operation (a LINEAR) |
| 2 | exp table: a U8 `[256]` weights tensor for the last record, 0xFFFF for the others. `table[0]` must be > 0 |
| 1, 1 | `w_mult` 1–255, `w_shift` 1–15: the step for the weights |
| 1, 1 | `b_mult` 1–255, `b_shift` 1–15: the step for the bias |
| 1, 1 | `back_mult` 1–255, `back_shift` 1–22: the gradient handed to the record before. Both 0 in the first record |
| 2 | 0 |

`wgl_open` also checks: records in increasing operation order; the chain rule above; `out ≤ 256` for every record that hands a gradient back (so `Σ_o W·g` stays within 22 bits); and that **no operation after a trainable one writes into the bytes of its input or output**, because learning reads them after the run. The exporter's memory planner keeps those tensors alive to the end. Also: a trainable weight may not be −128 (M could not stay within ±32,639); the last trainable LINEAR has no RELU flag; its output is a program output or the input of a later ARGMAX; each record reads the tensor the record before writes. All of these, and `n_learn` > 8, are `WGL_E_LEARN`. A byte 30 that does not match where the weights start is `WGL_E_HEADER`.

**Learn memory** (the caller provides it, `wgl_learn_memory(m)` bytes, nothing aligned, numbers low byte first):

```
steps    u32   learning steps taken
skipped  u32   rows left as they were, because the new row would have broken section 10
then for each record, in order:
  W   i8  [out, n]   the weights the forward pass uses:  W = (M + 128) >> 8
  M   i16 [out, n]   the master weights, within ±32,639, so W stays within ±127
  B   i24 [out]      the bias, within ±8,388,607
  G   i8  [out]      scratch: the last gradient
```

While learning is attached, the trainable LINEARs read `W` and `B` from this block instead of the file. The block is self-contained: save it (for example into an AppVar) and give it back later with `wgl_learn_resume`, which checks all of it first.

**One step**, `wgl_learn(m, target)`, after a successful `wgl_run` (else `WGL_E_LEARN`; `target` ≥ number of logits gives `WGL_E_ID`). All divisions round down, `>>` is an arithmetic shift (rounds down), `clamp(v, lo, hi)`.

1. *Gradient of softmax cross-entropy at the logits* `z` (I8, or I16 if WIDE), with the last record's table `e`:
   `top = max z`, `u_j = e[min(255, top − z_j)]`, `S = Σ u_j`, `p_j = (u_j · 127 + S / 2) / S`, `g_j = p_j − (j == target ? 127 : 0)`. So `g` is I8, within ±127.
2. *Back through the chain*, from the last record to the second, with **the weights before this step**: `h_i = Σ_o W[o,i] · g[o]`, then `g'_i = clamp((h_i · back_mult + (1 << (back_shift − 1))) >> back_shift, −127, 127)` with the record's own `back_mult/back_shift`, and `g'_i = 0` where the LINEAR before has the RELU flag and its output `y_i == 0`. Store each record's `g` in its `G`.
3. *Update* every record, rows `o` in order. With `x` its input:
   `M'[o,i] = clamp(M[o,i] − ((g[o] · x_i · w_mult + (1 << (w_shift − 1))) >> w_shift), −32639, 32639)`, `W'[o,i] = (M'[o,i] + 128) >> 8`,
   `B'[o] = clamp(B[o] − ((g[o] · b_mult + (1 << (b_shift − 1))) >> b_shift), −8388607, 8388607)`.
   If the new row breaks the LINEAR bound of section 10, the row keeps `W`, `M` and `B` and `skipped` grows by one. Otherwise the row takes the new values.
4. `steps` grows by one. The activations are now stale: the next `wgl_learn` needs a new `wgl_run`.

`g · x · w_mult` fits 24 bits (at most 127 · 128 · 255 + 2^14). `h` fits 22 bits because `out ≤ 256`. `h · back_mult`, and `S` when there are very many logits, need 32 bits; the runtime uses `int32_t`/`uint32_t` there, because `int` has 24 bits on the eZ80. The bias clamp at ±8,388,607 is never reached in practice: the row bound keeps `B` within ±4,194,303.

**C.**

```c
uint32_t wgl_learn_memory(const wgl_model_t *m);         /* 0: nothing to learn */
uint8_t  wgl_learn_start(wgl_model_t *m, uint8_t *mem);  /* weights from the file into mem; from now on the model uses them */
uint8_t  wgl_learn_resume(wgl_model_t *m, uint8_t *mem); /* mem holds a block saved before: checked, then used */
uint8_t  wgl_learn(wgl_model_t *m, uint8_t target);      /* one step, as above. 0 or a reason */
```

`WGL_E_LEARN` (13): the learn records, the learn memory or the order of calls is wrong. `wgl_learn_start` and `wgl_learn_resume` need a new run before the first step, and restart a run that is being stepped; a failed start or resume leaves learning off; `wgl_start` keeps learning on. Changing the inputs between `wgl_run` and `wgl_learn` is not detected. The target is one byte, so with more than 256 logits only the first 256 can be targets.

**Python.** The exporter turns a float learning rate into the integer steps:

```python
program = wg.export.compile(small, example=x[:1], argmax=True,
                            learn=wg.export.Learn(["head"], lr=0.05))   # names of nn.Linear layers
twin = wg.interp.Interpreter(program)
twin.learn_start()
for x, y in new_data:
    twin.run(x); twin.learn(y)          # exactly what wgl_learn will do, byte for byte
block = twin.learn_block()              # the same bytes as the C learn memory
better = wg.export.with_learned(program, block)   # a new .wgl with the learned weights in it
```

With `s_x`, `s_w` the scales of a record's input and weights and `G` its gradient scale (1 for the last record; for the others it follows from `back_mult/back_shift`), the steps approximate float SGD: `w_mult / 2^w_shift ≈ lr · 256 · G · s_x / (127 · s_w)` and `b_mult / 2^b_shift ≈ lr · G / (127 · s_x · s_w)`. A rate that can't be written this way (a step outside 2^−15 to 127.5) is an `ExportError` with the numbers. `Learn(layers, lr, headroom=2)`: trainable weights get the range `headroom · max(max|w|, 4/√n)`, and a trainable layer with no ReLU behind it gets the output range `max(headroom · calibrated, 8)`, so that a head that starts near zero still has room to grow. `back_mult/back_shift` aim for a typical |g'| of about 32: |h| is taken as rms(W) · |g|, with rms at least 16 and |g| = 127 · √2 at the logits or 32 · √out further back.

## 12. Targets

| Target | Where | Status is written in the target's README |
|---|---|---|
| Any computer | `runtime/` + `runtime/host.py` | the reference C build, tested against Python on every change |
| TI-84 Plus CE (eZ80, 48 MHz, 24-bit) | `targets/ti84ce/` | built with the CE C toolchain; tested on the emulated processor with a stub ROM (no TI code) |

`targets/ti84ce/` holds the bare-metal harness (boot code, linker script, a `main` that runs a model placed in flash), the Python driver that builds it and runs it in `cemu-headless`, and a calculator program that runs a model from an AppVar. `waggle.export.ti.to_8xv` writes the AppVar (at most 65,505 bytes of data). The toolchain and emulator are not in the repo: `WAGGLE_CEDEV` and `WAGGLE_CEMU` point to them, and tests that need them are skipped without them.

Porting to another machine needs: a C99 compiler, `<stdint.h>` with `int32_t`, and the memory `wgl_memory()` (+ `wgl_learn_memory()`) asks for. Define `WGL_SUM24` where `int24_t` exists. Nothing else.

## 13. Learning you can check

**Receipts.** The learn memory header has three numbers, not two: `steps u32, skipped u32, receipt u32` (12 bytes, then the records as in section 11). `wgl_learn_start` sets the receipt to 0. Every `wgl_learn` that returns `WGL_OK` sets

    receipt = CRC-32( receipt as 4 bytes, low first  ||  the n bytes of the first record's input x  ||  target )

(CRC-32 as in zlib, the same function that checks the file). `x` is what learning depends on: the frozen layers before it are fixed, so the receipt, the file and the rule determine every byte of the block. `wgl_learn_resume` takes the receipt as it is. In Python:

```python
twin.receipt                                         # the same number as the C block's
log = wg.learn.Log()                                 # or keep the inputs and targets yourself
verdict = wg.learn.verify(program, block, inputs, targets)   # replays from learn_start
verdict.same, verdict.steps, verdict.first_difference         # byte for byte, or where it parted
```

**Guarded learning.**

```c
/* Learns from n examples, then keeps what it learned only if the model gets at least as many of the k kept
 * examples right as before (prediction = the first largest logit of the last record). Otherwise the learn memory
 * is put back exactly as it was: steps, skipped and receipt included. spare: wgl_learn_memory(m) bytes.
 * An example is the bytes of input 0 followed by one target byte. Only for models with one input. */
uint8_t wgl_learn_guarded(wgl_model_t *m, const uint8_t *batch, uint16_t n,
                          const uint8_t *kept, uint16_t k, uint8_t *spare, bool *accepted);
```

Order: score the kept examples; copy the learn memory to `spare`; for each batch example, write its input, `wgl_run`, `wgl_learn(target)`; score again; if the new score is lower, copy `spare` back and `*accepted = false`. A reason from any run or step stops it, puts the memory back and is returned. The activations are stale afterwards. The promise: **learning never lowers the score on the kept examples**, for any batch. The Python twin has `Interpreter.learn_guarded(batch_inputs, batch_targets, kept_inputs, kept_targets) -> bool`, with the same bytes.

**Reading a block back.** `waggle learned MODEL.wgl BLOCK` (a `.8xv` AppVar or raw bytes) checks the block as `wgl_learn_resume` does, prints steps, skipped rows, the receipt and how far each layer moved from the file, verifies it against a log with `--log examples.npz` (arrays `inputs` and `targets`), and writes the learned model with `--freeze out.wgl`.
