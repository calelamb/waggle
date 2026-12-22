/* Written by `waggle probe make`. Timing, loading, the CRC and the text of the log. No printf, no heap. */
#include <string.h>

#include "probe.h"

static uint32_t probe_overhead;

void probe_calibrate(void)
{
    uint32_t i, best = 0xFFFFFFFFul;
    for (i = 0; i < 100; i++) {
        uint32_t start = waggle_port_ticks();
        uint32_t took = waggle_port_ticks() - start;
        if (took < best)
            best = took;
    }
    probe_overhead = best;
}

uint32_t probe_since(uint32_t start)
{
    uint32_t took = waggle_port_ticks() - start;
    return took > probe_overhead ? took - probe_overhead : 0;
}

int probe_open(wgl_model_t *m, const probe_sample_t *s)
{
    return wgl_open(m, s->model, s->model_bytes) == WGL_OK && wgl_memory(m) <= probe_memory_bytes;
}

void probe_load(wgl_model_t *m, const probe_sample_t *s)
{
    const uint8_t *from = s->inputs;
    uint8_t i;
    wgl_start(m, probe_memory);
    if (from == NULL)
        return;
    for (i = 0; i < m->n_inputs; i++) {
        uint32_t n = wgl_input_size(m, i);
        memcpy(wgl_input(m, i), from, n);
        from += n;
    }
}

/* CRC-32 as in zlib, one bit at a time: no table, speed does not matter here. */
static uint32_t probe_crc32(uint32_t crc, const uint8_t *p, uint32_t n)
{
    uint32_t i;
    uint8_t bit;
    for (i = 0; i < n; i++) {
        crc ^= p[i];
        for (bit = 0; bit < 8; bit++)
            crc = (crc >> 1) ^ (0xEDB88320ul & (0ul - (crc & 1ul)));
    }
    return crc;
}

uint32_t probe_crc_of_outputs(const wgl_model_t *m)
{
    uint32_t crc = 0xFFFFFFFFul;
    uint8_t i;
    for (i = 0; i < m->n_outputs; i++)
        crc = probe_crc32(crc, (const uint8_t *)wgl_output(m, i), wgl_output_size(m, i));
    return crc ^ 0xFFFFFFFFul;
}

char *probe_text(char *at, const char *text)
{
    size_t n = strlen(text);
    memcpy(at, text, n + 1);
    return at + n;
}

char *probe_number(char *at, uint32_t value)
{
    char digits[11];
    uint8_t n = sizeof digits - 1;
    digits[n] = '\0';
    do {
        digits[--n] = (char)('0' + value % 10);
        value /= 10;
    } while (value != 0);
    return probe_text(at, digits + n);
}
