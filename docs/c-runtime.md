# The C runtime

`runtime/` runs a `.wgl` file in whole numbers. The sources are `waggle.c`, `check.c`, `ops.c` and `kernels.c`, with the public header `waggle.h`.

## What it promises

- **No heap.** You give it the memory. It never calls `malloc`.
- **No floating point.** The scales in a file are for people; the runtime never reads them.
- **No recursion, and no globals that change.** Two models can run side by side.
- **A damaged file is refused.** Everything is checked before anything runs.
- **The same bytes as the Python interpreter.** The tests compare them.

It needs a C99 compiler and, from the standard library, only `<stdint.h>`, `<stdbool.h>`, `<stddef.h>` and the `mem...` functions of `<string.h>`.

## The calls

```c
uint8_t     wgl_open(wgl_model_t *m, const uint8_t *file, uint32_t size);
uint32_t    wgl_memory(const wgl_model_t *m);
void        wgl_start(wgl_model_t *m, uint8_t *memory);
void       *wgl_input(const wgl_model_t *m, uint8_t i);
const void *wgl_output(const wgl_model_t *m, uint8_t i);
uint32_t    wgl_input_size(const wgl_model_t *m, uint8_t i);
uint32_t    wgl_output_size(const wgl_model_t *m, uint8_t i);
uint8_t     wgl_run(wgl_model_t *m);
bool        wgl_step(wgl_model_t *m);
uint8_t     wgl_error(const wgl_model_t *m);
```

| Call | Does |
|---|---|
| `wgl_open` | Checks the whole file and proves its sums stay within 22 bits. Returns 0 or a `WGL_E_` reason. The file is not copied: it must stay where it is, for example in flash. On the eZ80 it costs about 13 ms per KB of int8 weights and 25 ms per KB of int4 or ternary, measured (LAB.md, W-023, W-025), so open once at start. |
| `wgl_memory` | Bytes of working memory (arena plus state) you have to provide. No alignment is needed. |
| `wgl_start` | Takes the memory and clears it. Call it again to reset a recurrent model. |
| `wgl_input`, `wgl_output` | Where input or output `i` lies, `NULL` if there is none. |
| `wgl_input_size`, `wgl_output_size` | Their sizes in bytes. |
| `wgl_run` | All operations. Returns 0 or a reason. |
| `wgl_step` | One operation, for programs that must stay responsive. `false` means finished, or failed (ask `wgl_error`). |

Inputs and outputs are the stored numbers, not real values: `I8` one byte, `I16` two bytes with the low byte first, `U8` one byte. The dtypes and scales are in the file; `waggle info` prints them.

| Reason | Name | Meaning |
|---|---|---|
| 0 | `WGL_OK` | |
| 1 | `WGL_E_SIZE` | too short, too long, or not the length the header says |
| 2 | `WGL_E_MAGIC` | not a WGL1 file |
| 3 | `WGL_E_CRC` | the file is damaged |
| 4 | `WGL_E_HEADER` | the header doesn't add up |
| 5 | `WGL_E_TENSOR` | a tensor is malformed or outside of its block |
| 6 | `WGL_E_OPERATION` | unknown operation, or a setting out of range |
| 7 | `WGL_E_SHAPE` | dtypes or shapes don't fit the operation |
| 8 | `WGL_E_OVERLAP` | an output overlaps an input |
| 9 | `WGL_E_IO` | an input or output of the model is not allowed |
| 10 | `WGL_E_ID` | while running: a token is outside of its table |
| 11 | `WGL_E_START` | run before open and start |
| 12 | `WGL_E_RANGE` | a sum could leave 22 bits for some input, so a 24-bit and a 64-bit machine could disagree (DESIGN.md, section 10) |
| 13 | `WGL_E_LEARN` | the learn records, the learn memory or the order of the learning calls is wrong |

## Learning on the device

A file compiled with `learn=Learn([...])` lets its last LINEAR layers learn (DESIGN.md, sections 11 and 13).

```c
uint32_t wgl_learn_memory(const wgl_model_t *m);           /* bytes of learn memory, 0 if nothing can learn */
uint8_t  wgl_learn_start(wgl_model_t *m, uint8_t *mem);     /* copies the file's weights into mem */
uint8_t  wgl_learn_resume(wgl_model_t *m, uint8_t *mem);    /* goes on with a saved learn memory, after checks */
uint8_t  wgl_learn(wgl_model_t *m, uint8_t target);         /* one step towards class `target`, after wgl_run */
uint8_t  wgl_learn_guarded(wgl_model_t *m, const uint8_t *batch, uint16_t n,
                           const uint8_t *kept, uint16_t k, uint8_t *spare, bool *accepted);
```

The order is `wgl_open`, `wgl_start`, `wgl_learn_start` (or `wgl_learn_resume`), then any number of `wgl_run` followed by `wgl_learn`. From `wgl_learn_start` on, the model computes with the learned weights in `mem`. To keep what it learned, save `mem` (for example to an AppVar) and give it to `wgl_learn_resume` next time.

- **The proof stays true.** A row whose new weights would let a sum leave 22 bits is not changed; the header counts such rows as skipped.
- **The twin predicts it.** `waggle.interp.Interpreter` with `learn_start`, `run` and `learn` gives the same learn memory, byte for byte, after every step.
- **Receipts.** The learn memory starts with `steps u32, skipped u32, receipt u32`. Every successful `wgl_learn` sets `receipt = CRC-32(receipt, the input of the first learning layer, target)`. `waggle learned MODEL.wgl BLOCK --log examples.npz` replays a log and says whether it is what the device learned from.
- **The guard.** `wgl_learn_guarded` learns from `n` examples (each: the bytes of input 0, then one target byte) and keeps the result only if the model still gets at least as many of the `k` kept examples right. Otherwise `mem` is put back exactly as it was. `spare` is `wgl_learn_memory(m)` bytes of scratch. It clears state and arena. Measured so far it costs more than it protects: it refuses most batches, and at a learning rate that forgets little it ends with the same accuracy on the kept kind of data and less on the new (LAB.md, W-011, W-018, W-030). Don't let it stand in for the next point.
- **Choose how it learns on the laptop.** The twin learns the same bytes as the device, so the learning rate, the layers and how much old data to mix in can be tried there against a stand-in for what the device will see. In example 04, rate 0.01 learned a new hand by 20 to 25 points and kept the printed digits within 2.3 points on four seeds, where 0.05 lost 5 to 8 points of them (LAB.md, W-029; `experiments/learning_settings.py`).

## A complete program

It reads the stored bytes of the inputs from standard input, runs the model once for each set, and prints the bytes of the outputs. A recurrent model keeps its state from one set to the next. The two arrays are fixed; make them as large as your model needs.

```c
#include <stdio.h>

#include "waggle.h"

static uint8_t file[65536];  /* the model; on a small machine this is flash */
static uint8_t memory[16384];

static int read_inputs(const wgl_model_t *m)
{
    uint8_t i;
    for (i = 0; i < m->n_inputs; i++)
        if (fread(wgl_input(m, i), 1, wgl_input_size(m, i), stdin) != wgl_input_size(m, i))
            return 0;
    return m->n_inputs > 0;
}

static void print_outputs(const wgl_model_t *m)
{
    uint8_t i;
    uint32_t k;
    for (i = 0; i < m->n_outputs; i++) {
        const uint8_t *out = wgl_output(m, i);
        for (k = 0; k < wgl_output_size(m, i); k++)
            printf("%u ", out[k]);
        printf("\n");
    }
}

int main(int argc, char **argv)
{
    wgl_model_t m;
    uint32_t size;
    uint8_t reason;
    FILE *f;
    if (argc != 2 || (f = fopen(argv[1], "rb")) == NULL) {
        fprintf(stderr, "usage: run MODEL.wgl < inputs\n");
        return 2;
    }
    size = (uint32_t)fread(file, 1, sizeof file, f);
    fclose(f);
    reason = wgl_open(&m, file, size);
    if (reason != WGL_OK || wgl_memory(&m) > sizeof memory) {
        fprintf(stderr, "cannot run this model (reason %u)\n", reason);
        return 1;
    }
    wgl_start(&m, memory);
    while (read_inputs(&m)) {
        reason = wgl_run(&m);
        if (reason != WGL_OK) {
            fprintf(stderr, "stopped with reason %u\n", reason);
            return 1;
        }
        print_outputs(&m);
    }
    return 0;
}
```

Save it as `run.c` in the repository root, then build and try it. `digits.wgl` is the file from [getting started](getting-started.md); its input is 35 bytes.

```sh
cc -std=c99 -Wall -Wextra -Werror -pedantic -O2 -Iruntime -o run run.c runtime/*.c
head -c 35 /dev/zero | ./run digits.wgl
```

From an installed copy, without the repository, the sources are in the folder that this prints:

```sh
python -c "from waggle.runtime import host; print(host.RUNTIME)"
```

## Build flags

The runtime compiles cleanly with `-std=c99 -Wall -Wextra -Werror -pedantic`. `make c` checks that with `cc` and, if it is there, `gcc`.

| Define | Effect |
|---|---|
| `WGL_SUM24` | Sums are held in `int24_t`. Use it where that type exists. The exporter keeps every sum within 22 bits. |
| `WGL_EZ80` | Implies `WGL_SUM24` and leaves out the C kernels of `kernels.c`, so that assembly versions can be linked instead. No such versions are in the repository yet. |

## Porting

Compile the four `.c` files with your C99 compiler, put the model where the processor can read it, and give the runtime `wgl_memory()` bytes. That is the whole port. The file is read byte by byte, so byte order and alignment of the machine don't matter.

To check a port, run the same model and inputs on the machine and in Python (`waggle run MODEL.wgl --input x.npy --raw`) and compare the numbers.
