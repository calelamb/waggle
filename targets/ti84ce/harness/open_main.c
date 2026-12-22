/* Measures what wgl_open costs, and how much of it is the CRC-32 and the proof of DESIGN.md, section 10, by
 * calling those two on their own as wgl_open does. For experiments/ez80_learning_and_open.py, which describes the
 * same formats (keep them in step). There is no TI code here.
 *
 *   models   flash 0x100000: u16 count, then per model u32 size and the file
 *   results  RAM 0xD06000: u32 DONE (written last), 4 unused bytes, then per model: the reason of wgl_open u8,
 *            CRC matches the header u8, every operation passes the proof u8, then the cycles of wgl_open, of the
 *            CRC and of the proof, u32 each
 */
#include <stdint.h>
#include <string.h>

#include "wgl_internal.h"

#define MODELS ((const uint8_t *)0x100000)
#define RESULTS ((uint8_t *)0xD06000)
#define DONE 0x57474C44ul

#define TIMER (*(volatile uint32_t *)0xF20000)       /* timer 1 */
#define CONTROL (*(volatile uint32_t *)0xF20030)

static uint32_t overhead;
static wgl_model_t model;

/* As in main.c: the timer is stopped before it is read. */
static void restart(void)
{
    CONTROL = 0;
    TIMER = 0;
    CONTROL = 1 | 1 << 9;
}

static uint32_t elapsed(void)
{
    uint32_t took;
    CONTROL = 0;
    took = TIMER;
    return took > overhead ? took - overhead : 0;
}

/* wgl_range_ok for every operation; the tensors it looks at are read outside of the timed part. */
static uint32_t proof_cycles(bool *fits)
{
    uint32_t total = 0;
    uint16_t i;
    for (i = 0; i < model.n_ops; i++) {
        wgl_op_t op;
        wgl_tensor_t x[4];
        uint8_t k;
        bool ok;
        (void)wgl_read_operation(&model, i, &op);
        for (k = 0; k < op.n; k++)
            (void)wgl_read_tensor(&model, op.in[k], &x[k]);
        restart();
        ok = wgl_range_ok(&model, &op, x);
        total += elapsed();
        *fits = *fits && ok;
    }
    return total;
}

static void measure(const uint8_t *file, uint32_t size, uint8_t *out)
{
    uint32_t cycles[3] = { 0, 0, 0 }, crc = 0;
    bool fits = true;
    restart();
    out[0] = wgl_open(&model, file, size);
    cycles[0] = elapsed();
    if (out[0] == WGL_OK) {
        restart();
        crc = wgl_crc32_update(0, file + WGL_HEADER_BYTES, size - WGL_HEADER_BYTES);
        cycles[1] = elapsed();
        cycles[2] = proof_cycles(&fits);
    }
    out[1] = out[0] == WGL_OK && crc == wgl_rd32(file + 24);
    out[2] = fits;
    memcpy(out + 3, cycles, sizeof cycles);
}

int main(void)
{
    const uint8_t *p = MODELS + 2;
    uint8_t *out = RESULTS + 8;
    uint16_t i, count = wgl_rd16(MODELS);
    uint32_t done = DONE;
    overhead = 0;
    restart();
    overhead = elapsed();
    for (i = 0; i < count; i++, out += 15) {
        uint32_t size = wgl_rd32(p);
        measure(p + 4, size, out);
        p += 4 + size;
    }
    memcpy(RESULTS, &done, 4);
    return 0;
}
