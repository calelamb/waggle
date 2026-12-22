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

`verdict.steps` is the number of examples replayed. A block holds only its last receipt, so `first_difference` runs the CRC back through the log: with as many examples as steps it names one changed target or one changed byte of the first record's input; if the log is longer and its start matches, it is `steps`; otherwise it is None (two changes, a shorter log or an altered block). `verify` replays the log as one sequence from a cleared state, so it is exact for models without state. A device that learns with the guard must log only the accepted batches, because a refusal restores the receipt.

**Guarded learning.**

```c
/* Learns from n examples, then keeps what it learned only if the model gets at least as many of the k kept
 * examples right as before (prediction = the first largest logit of the last record). Otherwise the learn memory
 * is put back exactly as it was: steps, skipped and receipt included. spare: wgl_learn_memory(m) bytes.
 * An example is the bytes of input 0 followed by one target byte. Only for models with one input. */
uint8_t wgl_learn_guarded(wgl_model_t *m, const uint8_t *batch, uint16_t n,
                          const uint8_t *kept, uint16_t k, uint8_t *spare, bool *accepted);
```

Order: score the kept examples; copy the learn memory to `spare`; for each batch example, write its input, `wgl_run`, `wgl_learn(target)`; score again; if the new score is lower, copy `spare` back and `*accepted = false`. A reason from any run or step stops it, puts the memory back and is returned. The activations are stale afterwards. The promise: **learning never lowers the score on the kept examples**, for any batch. The state and arena are cleared (as by `wgl_start`) before the first scoring, before the batch and before the second scoring, so the score depends only on the learn memory; the caller's state is gone afterwards. `k = 0` always accepts. Refusals, in this order: not opened or not started, `WGL_E_START`; more than one input, `WGL_E_IO`; learning not attached, or a NULL `spare`, `batch`, `kept` or `accepted`, `WGL_E_LEARN`. On any reason `*accepted` is false. (W-011: judged batch by batch, this guard refuses almost everything, because learning first costs the kept set and then wins it back. Judge whole passes; see W-018.) The Python twin has `Interpreter.learn_guarded(batch_inputs, batch_targets, kept_inputs, kept_targets) -> bool`, with the same bytes.

**Reading a block back.** `waggle learned MODEL.wgl BLOCK` (a `.8xv` AppVar or raw bytes) checks the block as `wgl_learn_resume` does, prints steps, skipped rows, the receipt and how far each layer moved from the file, verifies it against a log with `--log examples.npz` (arrays `inputs` and `targets`), and writes the learned model with `--freeze out.wgl`.

## 14. Proofs about the shipped bytes

An engineer can test a model on the inputs they thought of. Waggle also answers for the inputs they didn't: **what does this model do on every input in a set?** The answer is a proof, not a sample. It concerns the integer program itself, the bytes that run on the device, not the float model it came from. Float verifiers are unsound for quantized networks because they ignore the rounding the device does ([Henzinger, Lechner and Žikelić 2021](https://arxiv.org/abs/2012.08185)). Here the rounding is part of the semantics, and section 10 plus W-001 tie those semantics to the device byte for byte.

```python
from waggle import prove
box = prove.Box.around(program, x, eps=2)            # every input within 2 stored steps of x, per number
verdict = prove.prove(program, box, prove.Class(3))  # or prove.Never(c), prove.Range(lo, hi), prove.Where(fn)
verdict.status            # "proved", "false" or "unknown" (the time or node budget ran out)
verdict.counterexample    # for "false": the inputs (stored numbers) and what the model answered
prove.check(program, box, prove.Class(3), verdict.certificate)   # re-checks the proof without the search
```

**Sets of inputs.** All sets use stored numbers.
- `Box(lo, hi)`: per input tensor, the lowest and highest value of every number. A scalar spreads over the tensor.
- `Box.around(program, x, eps)` clips to the dtype's limits. `Box.all(program)` covers every input the device can be given.
- `Points(arrays)` is a finite list of inputs. `Points.flips(x, k, low, high)` is every input that differs from a two-valued input `x` in at most `k` places, for example pixels that are off (`low`) or on (`high`).

**Properties.**
- `Class(c)`: the answer is `c`. The answer is the first largest number of the class output: the ARGMAX's input if the program ends in ARGMAX, otherwise its output 0.
- `Never(c)`: the answer is never `c`.
- `Range(lo, hi, output=0)`: every number of an output lies in [lo, hi].
- `Where(fn)`: `fn` gets the outputs of a batch and returns one bool per row. Bounds cannot decide it, so it is proved only by visiting every point.

**State.** By default the state is fresh: zeros, as after `wgl_start`. With `state="any"`, every state number may take any value of its dtype. A proof covers one call. To prove a learned model, prove `with_learned(program, block)`.

**Bounds.** `bounds(program, box)` gives, for every tensor, the lowest and highest whole number it can hold, operation by operation:
- **Weighted sums** (LINEAR, the convolutions, EMBED_SUM): the lower bound takes each weight's sign into account.
- **Requantizing:** it is monotone, because `mult` is 1 to 255.
- **Products of two activations** (MUL, MATMUL, WSUM): use all four corner products.
- **LUT and EMBED:** take the smallest and largest entry in the reachable rows.
- **MAXPOOL** is monotone.
- **SOFTMAX** is bounded by [0, 127] unless its inputs are exact.

**An operation whose inputs are all exact numbers is computed exactly**, with the interpreter's own kernel. So on a one-point box the bounds equal the run, and that rule is what makes the search below complete. The bounds are sound: every run with an input in the box stays inside them. Tests check this against the interpreter on random programs.

**The answer from bounds.** `Class(c)` holds on a box if:
- `lo[c] > hi[j]` for every `j < c`, and
- `lo[c] >= hi[j]` for every `j > c`, because a tie goes to the first index, as in the runtime.

**The search** is depth-first and deterministic, lower half first. For each box:
1. If the bounds prove the property, the box is a leaf.
2. Run a few points of the box exactly: its centre, its lowest and highest corners, and 30 corners drawn by a generator seeded with the node number. A near tie usually breaks in a corner, where the centre never looks. If the property fails at one, the answer is `"false"`, with the first such input.
3. If the box has at most `enumerate_below` points (default 4,096), run them all in one batch. The first failure in row-major order is the counterexample; if none fails, the box is a leaf.
4. Otherwise, split the input number with the widest range at its middle.

On a finite box the search always ends, and it is complete: it gives `"proved"` or `"false"` unless the budget (`seconds`, `nodes`) runs out first. For `Points`, every point is run in batches.

**Batched runs.** `evaluate(program, batch)` runs many inputs at once with the same integer arithmetic. Tests check it row by row against `Interpreter`.

**Certificates.** A certificate records the split tree in preorder: `S input number cut` for each split, and `B` (bounds) or `E` (every point run) for each leaf. `check` replays it without the search and without the points tried before a split. It checks every leaf and that the splits cover the box. Someone who distrusts the search heuristics trusts only `bounds`, `evaluate` and a 30-line replay.

**Command line.**

    waggle prove MODEL.wgl --around X.npy (--eps N | --flips K [--low L --high H]) [--class C]
    waggle prove MODEL.wgl --all (--never C | --range LO HI [--output I]) [--seconds S]

- `--around` makes one proof per row of X. The default class is the model's own answer at that row.
- The command prints how many rows were proved, refuted and left unknown, and the first counterexamples. `--save CX.npy` keeps the counterexamples.
- Exit status: 0 if all were proved, 1 if any was refuted, 3 if any is unknown.

**Not covered.** Sequences of calls, timing, and the float model. A proof assumes the runtime computes as the interpreter does. W-001 and the equivalence tests support that for accepted files; they don't prove it.

**Prior work.** Bit-precise verification of quantized networks is a research field: SMT over bit vectors ([Giacobbe et al. 2020](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7480702/)), the PSPACE-hardness result above, and integer linear programming ([Huang et al. 2023](https://arxiv.org/abs/2312.12679)). What is believed new here is the combination:
- The verified semantics are the runtime's own, checked against C on a 24-bit processor.
- The verifier ships in the toolchain that makes the file.
- It returns a certificate with a short checker.
- The models are small enough for complete answers to be routine.

## 15. Fit to a budget

"Which model is best for my chip?" is usually answered by flashing, measuring and guessing again. Waggle answers it from data and a budget. Every number in the answer is exact accuracy from the twin, cycles measured on the device's processor, or bytes counted in the file.

```python
from waggle import fit
result = fit.search(build, fit.grid(hidden=[(8,), (16,), (32,), (16, 16)], weights=["int8", "int4", "ternary"]),
                    train=loader, test=(x, y), example=x[:1], device="ti84ce",
                    budget=fit.Budget(ms=20, ram=4000, file=4096), epochs=6, fine=4, seed=0)
print(result)                # every candidate: accuracy, ms, RAM, file bytes, and whether it fits or why not
result.front                 # Pareto-best: no other candidate fits and is as accurate, as fast and as small
result.best.program          # the most accurate candidate inside the budget (ties: faster, then smaller)
```

**Candidates.** `build(config)` returns a float `nn.Module`, and a config is a dict. `fit.grid(**lists)` makes every combination. The keys `weights` (default `"int8"`) and `keep` (layer names kept at int8) go to `quant.prepare`; the rest go to `build`. `fit.search` also takes a plain list of configs.

**For each candidate:**
1. **Cost first.** Build it, prepare it, calibrate on one batch, compile it and call `device.report`.
   - Time, RAM and file size depend only on shapes and dtypes, not on the trained values, so a candidate over budget is dropped untrained, with the reason.
   - If the untrained compile fails, train it anyway and judge it after training.
2. **Train and measure.** Train in float (`epochs`), then `prepare`, fine-tune (`fine`), `calibrate` and `compile`.
   - Accuracy is measured on `test` by running the compiled program on the integer twin, which is exactly what the device would answer.
   - The float accuracy is reported beside it.
3. **Learning memory.** With `learn=Learn(...)`, the candidate is compiled for on-device learning, and the learn memory counts against the RAM budget.

**Determinism.** Each candidate is seeded from `(seed, config)`, so the table doesn't depend on the order of the candidates.

**Result.**
- One row per candidate: config, accuracy (twin), float accuracy, ms (device model, labelled measured or estimate), RAM, file bytes, fits or the reason it doesn't, and seconds spent.
- `front` is the Pareto set over (accuracy up, ms down, file down) among candidates that fit. `best` is the most accurate of those.

**Held out.** `best` is chosen on `test`, so its `test` accuracy is optimistic (W-015: by 1.5 points). `holdout=(x, y)` is measured on the twin for every trained candidate and never used to choose; the table shows it as `held`.

**Not in 0.1.** Early stopping of weak candidates (successive halving), a search over operations, and a search over learning rates.

**Prior work.** Hardware-aware architecture search for microcontrollers is a field: MCUNet's TinyNAS with its co-designed engine ([Lin et al. 2020](https://arxiv.org/abs/2007.10319)), per-operation latency tables measured on the chip ([MicroNAS](https://arxiv.org/abs/2310.18384)), and mixed-precision search for MCUs. Waggle claims nothing new about the search. What it adds is the honesty of the table: no float stand-in for the device's accuracy, and no operation count standing in for its time.

## 16. Any chip

The cost model in section 8 comes from one emulated processor. `waggle probe` gives any chip with a C99 compiler the same model in one run. The same run also checks that the port gives the twin's bytes.

    waggle probe make DIR [--samples 30] [--seed 0] [--repeat 5] [--ram 16384]
    # build DIR with the chip's compiler and its port, run it, save what it prints to LOG
    waggle probe read LOG --name mychip --ram BYTES --file BYTES [--title TEXT] [-o mychip.toml]
    waggle report MODEL.wgl --device mychip.toml

**What `make` writes:**
- `DIR/runtime/`: the runtime's C sources, copied.
- `DIR/probe_programs.c`: one-operation programs of random shapes, from the same sampler as `targets/ti84ce/measure.py`. Each comes with its input bytes and the CRC-32 of the output bytes the twin gives.
- `DIR/probe_main.c`: runs each program `repeat` times from a fresh start, keeps the fewest ticks, and checks the CRC. All memory is static and sized to the largest sample; every sample fits in `--ram`.
- `DIR/waggle_port.h`: what a port supplies, `WAGGLE_PORT_HZ` (ticks per second), `uint32_t waggle_port_ticks(void)` and `void waggle_port_line(const char *line)`.
- `DIR/port_host.c`: a port for any POSIX computer (`clock_gettime`, nanoseconds).
- `DIR/README.md`: the steps for a new chip.

**The log.** The first line is `waggle-probe 1 hz=HZ samples=N`. Then comes one line per sample: `OP DTYPE outputs terms calls ticks ok` (ok is 1 if the CRC matched). Then `run-overhead TICKS`, then `end`.

**`read`.**
- For each operation and dtype it fits `cycles = a + b·outputs + c·terms + d·calls` with the same least-squares fit as `measure.py`. Ticks become cycles at HZ.
- It writes a device table in the same schema as `ti84ce.toml`, with `file_bytes` as the generic name for the largest model file. `appvar_bytes` stays in `ti84ce.toml`, and `report` reads either.
- **A log with a CRC mismatch gets no cost model.** The chip's runtime gives other bytes than the twin, which is a bug, so `read` names the first sample that differs and stops.

`device.report`, `waggle report --device` and `fit.search(device=...)` take either a known name or a path to a `.toml` file.

**Prior work.** Per-operation latency tables measured on the target are known ([MicroNAS](https://arxiv.org/abs/2310.18384), [ChamNet](https://arxiv.org/abs/1812.08934)). Waggle adds three things:
- The same run checks that the port is bit-exact.
- A port is two functions and a constant.
- The output plugs straight into `report` and `fit`.

## 17. Choosing how the device learns

A device that learns in the field can forget what it shipped knowing, and nobody sees it happen. The guard in section 13 was meant to stop that, and measured it doesn't: it refuses most batches, and a slack doesn't help, because the loss comes early in a stream and is later partly won back (LAB.md, W-011, W-018, W-019, W-030).

What does work is to choose the settings before shipping. The twin learns the same bytes as the device (section 13), so a stand-in for what the device will see can be learned on the laptop at each setting, and measured on held-out examples of both kinds. One stand-in stream is not enough: a setting chosen on it broke a 3-point bound on a new stream on 3 of 4 seeds (W-031). The call that keeps its word:

```python
result = wg.fit.learning(small, example, layers=["0", "2"],
                         new=my_samples, rehearse=kept, new_test=my_test, keep_test=old_test,  # 2,000 or more
                         rates=(0.05, 0.02, 0.01, 0.005, 0.002), mixes=((1, 2), (1, 1)), passes=(3, 5),
                         folds=3, bound="pooled", most_forgotten=0.03, least_gained=0.15)
print(result)                     # every setting: new and kept, on every stream
result.best                       # None means no setting meets both: the tool says no
result.best.programs              # the file to send (one per pass if a rate per pass was asked for)
```

Each target is judged by the stand-in that measured fair for it:

- **The kept kind is a promise.** Forgetting is what the owner can't see. Each setting also learns 3 folds of the samples (parts that share none, each repeated to full length). A fold forgets like a new stream does (+0.2 points on average, W-035), so the spread of fold losses around the samples' own loss, pooled over every setting, measures how far a new stream can land. A setting is kept if its loss on the samples plus 1.645 times that spread is within `most_forgotten`. With 2,000 kept test examples, not 300: the coarser ruler moved results by about 1.5 points (W-033).
- **The new kind is an expectation.** Learning too little is visible. It is judged and ranked on the samples as given: a new stream gained 0.7 points less on average, sd 2.2 (W-039). Folds can't stand in here; learning from a third of the samples, they gain about 8 points less. `least_gained` makes the tool say no rather than pick a setting that learns too little.

Measured on example 04, on 16 models never used in designing this (W-040): a setting was picked for 5, and on a new stream of new samples every one kept the print within 3 points (the worst lost 1.5) and gained on the hand between 1.4 points under and 2.2 over what the tool expected. Over all the runs of this design the print promise held on 28 of 28 picks. On the other 11 models no setting reached 15 points on the hand within the bound, at any rate from 0.05 to 0.002, 3 or 5 passes, any mix, or a rate halving each pass (W-036, W-037). For those, the setting is not the lever; the model or the learning rule is (LAB.md, W-041, W-042). A choice takes about a minute a model on a laptop.

`rates` may also hold a tuple, a rate per pass: the device then keeps one file per rate and goes on with `wgl_learn_resume` between passes, which the twin learns exactly. It bought nothing in example 04 (W-037).

In example 04, on the streams it was chosen on, the rate was the whole lever: 0.05 lost 5 to 8 points of the printed digits, 0.01 lost at most 2.3 on four seeds and still learned the new hand by 20 to 25 points. The share of rehearsed examples moved the result by under 2 points (W-029). Learning only the last layer forgot more, not less (W-028).

**Prior work.** Choosing learning rates and replay ratios for continual learning on a validation stream is standard practice ([Mai et al., 2022](https://arxiv.org/abs/2101.10423) survey it). What is new here is that the choice is made on a twin that is bit-exact with the device's learning, so what was measured is what the device does on that stream, not an estimate of it.
