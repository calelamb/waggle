/* The records of the AppVar WGLDATA (written by waggle.export.ti.pack_dataset). Plain C99, no calculator calls.
 * Layout, low byte first: "WGD1", u16 count, u16 bytes of one input, then count records of input + 1 label byte. */
#ifndef WGL_DATASET_H
#define WGL_DATASET_H

#include <stdbool.h>
#include <stdint.h>

typedef struct {
    const uint8_t *records;
    uint16_t count, input_bytes;
} wgd_t;

/* false: not a dataset, or its length doesn't match its header. */
bool wgd_open(wgd_t *set, const uint8_t *data, uint32_t size);
const uint8_t *wgd_input(const wgd_t *set, uint16_t i);
uint8_t wgd_label(const wgd_t *set, uint16_t i);
/* The class a model says: a single output byte is the class itself, else the place of the largest signed byte. */
uint8_t wgd_class(const uint8_t *output, uint32_t bytes);

#endif
