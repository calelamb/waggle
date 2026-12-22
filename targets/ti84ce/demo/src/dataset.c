#include <string.h>

#include "dataset.h"

bool wgd_open(wgd_t *set, const uint8_t *data, uint32_t size)
{
    if (size < 8 || memcmp(data, "WGD1", 4) != 0)
        return false;
    set->count = (uint16_t)(data[4] | ((uint16_t)data[5] << 8));
    set->input_bytes = (uint16_t)(data[6] | ((uint16_t)data[7] << 8));
    set->records = data + 8;
    if (set->count == 0 || set->input_bytes == 0)
        return false;
    return size - 8 == (uint32_t)set->count * ((uint32_t)set->input_bytes + 1);
}

const uint8_t *wgd_input(const wgd_t *set, uint16_t i)
{
    return set->records + (uint32_t)i * ((uint32_t)set->input_bytes + 1);
}

uint8_t wgd_label(const wgd_t *set, uint16_t i)
{
    return wgd_input(set, i)[set->input_bytes];
}

uint8_t wgd_class(const uint8_t *output, uint32_t bytes)
{
    const int8_t *logits = (const int8_t *)output;
    uint32_t i, best = 0;
    if (bytes == 1)
        return output[0];
    for (i = 1; i < bytes && i < 256; i++)
        if (logits[i] > logits[best])
            best = i;
    return (uint8_t)best;
}
