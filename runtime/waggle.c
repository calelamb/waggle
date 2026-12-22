/* Opening a model and running it. */
#include <stddef.h>
#include <string.h>

#include "wgl_internal.h"

const uint32_t wgl_model_bytes = sizeof(wgl_model_t);

/* CRC-32 as in zlib, four bits at a time: small table, no memory to fill first. `crc` is the CRC of what
 * came before, 0 at the start, so a CRC can be made in pieces. */
uint32_t wgl_crc32_update(uint32_t crc, const uint8_t *p, uint32_t n)
{
    static const uint32_t table[16] = {
        0x00000000ul, 0x1DB71064ul, 0x3B6E20C8ul, 0x26D930ACul, 0x76DC4190ul, 0x6B6B51F4ul, 0x4DB26158ul,
        0x5005713Cul, 0xEDB88320ul, 0xF00F9344ul, 0xD6D6A3E8ul, 0xCB61B38Cul, 0x9B64C2B0ul, 0x86D3D2D4ul,
        0xA00AE278ul, 0xBDBDF21Cul
    };
    uint32_t i;
    crc ^= 0xFFFFFFFFul;
    for (i = 0; i < n; i++) {
        crc ^= p[i];
        crc = (crc >> 4) ^ table[crc & 15u];
        crc = (crc >> 4) ^ table[crc & 15u];
    }
    return crc ^ 0xFFFFFFFFul;
}

static uint8_t wgl_read_header(wgl_model_t *m, const uint8_t *file, uint32_t size)
{
    uint32_t start;
    if (size < WGL_HEADER_BYTES || size > WGL_MAX_BYTES)
        return WGL_E_SIZE;
    if (memcmp(file, "WGL1", 4) != 0)
        return WGL_E_MAGIC;
    m->file = file;
    m->size = size;
    m->n_tensors = wgl_rd16(file + 4);
    m->n_ops = wgl_rd16(file + 6);
    m->arena_size = wgl_rd32(file + 8);
    m->state_size = wgl_rd32(file + 12);
    m->weights_start = wgl_rd32(file + 16);
    m->n_inputs = file[28];
    m->n_outputs = file[29];
    m->n_learn = file[30];
    start = (uint32_t)(wgl_operation_at(m, m->n_ops) - file) + WGL_RECORD_BYTES * m->n_learn;
    if (file[31] != 0 || m->weights_start != start)
        return WGL_E_HEADER;
    if (start > size || wgl_rd32(file + 20) != size - start)
        return WGL_E_SIZE;
    if (wgl_crc32_update(0, file + WGL_HEADER_BYTES, size - WGL_HEADER_BYTES) != wgl_rd32(file + 24))
        return WGL_E_CRC;
    return WGL_OK;
}

uint8_t wgl_open(wgl_model_t *m, const uint8_t *file, uint32_t size)
{
    uint8_t reason;
    memset(m, 0, sizeof *m);
    /* The offsets of a refused file must not be used, so it is forgotten again. */
    reason = wgl_read_header(m, file, size);
    if (reason == WGL_OK)
        reason = wgl_check(m);
    if (reason != WGL_OK) {
        memset(m, 0, sizeof *m);
        m->error = reason;
    }
    return reason;
}

uint32_t wgl_memory(const wgl_model_t *m)
{
    return m->arena_size + m->state_size;
}

void wgl_start(wgl_model_t *m, uint8_t *memory)
{
    m->memory = memory;
    m->next = 0;
    m->ran = false;
    if (memory != NULL && m->file != NULL)
        memset(memory, 0, wgl_memory(m));
}

/* Tensor number `index` in memory, or NULL. */
static uint8_t *wgl_place(const wgl_model_t *m, uint16_t index, uint32_t *bytes)
{
    wgl_tensor_t t;
    if (m->file == NULL || wgl_read_tensor(m, index, &t) != WGL_OK)
        return NULL;
    *bytes = t.bytes;
    if (m->memory == NULL)
        return NULL;
    return m->memory + (t.kind == WGL_STATE ? m->arena_size : 0) + t.offset;
}

void *wgl_input(const wgl_model_t *m, uint8_t i)
{
    uint32_t bytes = 0;
    return i < m->n_inputs ? wgl_place(m, wgl_io(m, i), &bytes) : NULL;
}

const void *wgl_output(const wgl_model_t *m, uint8_t i)
{
    uint32_t bytes = 0;
    return i < m->n_outputs ? wgl_place(m, wgl_io(m, (uint32_t)m->n_inputs + i), &bytes) : NULL;
}

uint32_t wgl_input_size(const wgl_model_t *m, uint8_t i)
{
    uint32_t bytes = 0;
    if (i < m->n_inputs)
        (void)wgl_place(m, wgl_io(m, i), &bytes);
    return bytes;
}

uint32_t wgl_output_size(const wgl_model_t *m, uint8_t i)
{
    uint32_t bytes = 0;
    if (i < m->n_outputs)
        (void)wgl_place(m, wgl_io(m, (uint32_t)m->n_inputs + i), &bytes);
    return bytes;
}

bool wgl_step(wgl_model_t *m)
{
    uint8_t reason;
    if (m->file == NULL || m->memory == NULL) {
        m->error = WGL_E_START;
        return false;
    }
    if (m->next == 0) {
        m->error = WGL_OK;
        m->ran = false;
    }
    if (m->next >= m->n_ops)
        return false;
    reason = wgl_run_operation(m, m->next);
    m->next++;
    if (reason == WGL_OK && m->next < m->n_ops)
        return true;
    m->error = reason;
    m->next = 0;
    m->ran = reason == WGL_OK;
    return false;
}

uint8_t wgl_run(wgl_model_t *m)
{
    m->next = 0;
    while (wgl_step(m)) {
    }
    return m->error;
}

uint8_t wgl_error(const wgl_model_t *m)
{
    return m->error;
}
