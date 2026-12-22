/* Waggle: runs a .wgl model in whole numbers. C99, no heap, no floating point, no recursion, no globals.
 *
 *     wgl_model_t m;
 *     if (wgl_open(&m, file, size) != WGL_OK) ...          the file stays where it is, for example in flash
 *     wgl_start(&m, memory);                               wgl_memory(&m) bytes, clears the state
 *     memcpy(wgl_input(&m, 0), x, wgl_input_size(&m, 0));
 *     if (wgl_run(&m) == WGL_OK) ... wgl_output(&m, 0) ...
 *
 * The sources are all the .c files of this folder.
 *
 * A model with trainable layers can go on learning (DESIGN.md, section 11):
 *
 *     wgl_learn_start(&m, mem);                            wgl_learn_memory(&m) bytes; save them to keep what was learned
 *     wgl_run(&m); wgl_learn(&m, label);                   one step for each example
 *
 * or in batches that are kept only if the model is no worse for them (DESIGN.md, section 13):
 *
 *     wgl_learn_guarded(&m, batch, n, kept, k, spare, &accepted);
 */
#ifndef WAGGLE_H
#define WAGGLE_H

#include <stdbool.h>
#include <stdint.h>

enum {
    WGL_OK = 0,
    WGL_E_SIZE = 1,      /* too short, too long, or not the length the header says */
    WGL_E_MAGIC = 2,     /* not a WGL1 file */
    WGL_E_CRC = 3,       /* the file is damaged */
    WGL_E_HEADER = 4,    /* the header doesn't add up */
    WGL_E_TENSOR = 5,    /* a tensor is malformed or outside of its block */
    WGL_E_OPERATION = 6, /* unknown operation, or a setting out of range */
    WGL_E_SHAPE = 7,     /* dtypes or shapes don't fit the operation */
    WGL_E_OVERLAP = 8,   /* an output overlaps an input */
    WGL_E_IO = 9,        /* an input or output of the model is not allowed */
    WGL_E_ID = 10,       /* while running: a token is outside of its table */
    WGL_E_START = 11,    /* run before open and start */
    WGL_E_RANGE = 12,    /* a sum could leave 22 bits, so machines could disagree */
    WGL_E_LEARN = 13     /* the learn records, the learn memory or the order of calls is wrong */
};

typedef struct {
    const uint8_t *file;
    uint8_t *memory;
    uint32_t size, arena_size, state_size, weights_start;
    uint16_t n_tensors, n_ops, next;
    uint8_t n_inputs, n_outputs, error, n_learn;
    bool ran;       /* a run has finished and nothing was learned from it yet */
    uint8_t *learn; /* the learn memory while learning is attached, else NULL */
} wgl_model_t;

extern const uint32_t wgl_model_bytes; /* sizeof(wgl_model_t), for callers that are not written in C */

/* 0, or a WGL_E_ reason. Checks the whole file; a refused model does nothing when run. */
uint8_t wgl_open(wgl_model_t *m, const uint8_t *file, uint32_t size);
/* Bytes of arena plus state that the caller has to provide. */
uint32_t wgl_memory(const wgl_model_t *m);
/* Takes the memory and clears it, the state included. Call it again to reset. */
void wgl_start(wgl_model_t *m, uint8_t *memory);
/* Where input or output i lies, and how many bytes it has. NULL and 0 if there is none. */
void *wgl_input(const wgl_model_t *m, uint8_t i);
const void *wgl_output(const wgl_model_t *m, uint8_t i);
uint32_t wgl_input_size(const wgl_model_t *m, uint8_t i);
uint32_t wgl_output_size(const wgl_model_t *m, uint8_t i);
/* The whole model, from the first operation. 0, or a WGL_E_ reason. */
uint8_t wgl_run(wgl_model_t *m);
/* One operation. true: there are more. false: that was the last one, or it failed (see wgl_error). */
bool wgl_step(wgl_model_t *m);
uint8_t wgl_error(const wgl_model_t *m);

/* Bytes of learn memory that the caller has to provide. 0: there is nothing to learn. */
uint32_t wgl_learn_memory(const wgl_model_t *m);
/* Copies the weights of the file into mem; from now on the model uses them. 0, or a WGL_E_ reason. */
uint8_t wgl_learn_start(wgl_model_t *m, uint8_t *mem);
/* mem holds a block saved before: all of it is checked, then used. On a refusal learning stays off. */
uint8_t wgl_learn_resume(wgl_model_t *m, uint8_t *mem);
/* One learning step towards class `target`, after a successful wgl_run. 0, or a WGL_E_ reason. */
uint8_t wgl_learn(wgl_model_t *m, uint8_t target);
/* Learns from the n examples of `batch`, and keeps what it learned only if the model then gets at least as
 * many of the k examples of `kept` right as before; else the learn memory is put back byte for byte.
 * An example is the bytes of input 0 followed by one target byte. spare: wgl_learn_memory(m) bytes.
 * The state is cleared before the kept examples, before the batch and before the kept examples again,
 * and a new run is needed afterwards. 0, or a WGL_E_ reason: then nothing was learned. */
uint8_t wgl_learn_guarded(wgl_model_t *m, const uint8_t *batch, uint16_t n, const uint8_t *kept, uint16_t k,
                          uint8_t *spare, bool *accepted);

#endif
