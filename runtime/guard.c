/* Guarded learning (DESIGN.md, section 13): learn from a batch, and keep it only if the model still gets at
 * least as many of the kept examples right. waggle/interp.py does the same, byte for byte.
 *
 * Each of the three passes (score, learn, score) starts with a cleared memory, so the score depends on
 * nothing but the learn memory, also in a model that keeps state between runs. */
#include <stddef.h>
#include <string.h>

#include "wgl_internal.h"

/* What the model says after a run: the first largest logit of the last record. */
static uint32_t wgl_prediction(const wgl_model_t *m)
{
    wgl_record_t r;
    wgl_op_t op;
    wgl_tensor_t y;
    const uint8_t *z;
    uint32_t j, best = 0;
    bool wide;
    wgl_read_record(m, m->n_learn - 1u, &r);
    (void)wgl_read_operation(m, r.op, &op);
    (void)wgl_read_tensor(m, op.out, &y);
    z = wgl_data(m, op.out);
    wide = (op.flags & WGL_WIDE) != 0;
    for (j = 1; j < y.count; j++)
        if (wgl_logit(z, wide, j) > wgl_logit(z, wide, best))
            best = j;
    return best;
}

/* One example of `size` input bytes, into the model and through it. */
static uint8_t wgl_show(wgl_model_t *m, const uint8_t *example, uint32_t size)
{
    memcpy(wgl_input(m, 0), example, size);
    return wgl_run(m);
}

/* How many of the kept examples the model gets right. */
static uint8_t wgl_score(wgl_model_t *m, const uint8_t *kept, uint16_t k, uint16_t *right)
{
    uint32_t size = wgl_input_size(m, 0);
    uint16_t i;
    wgl_start(m, m->memory);
    *right = 0;
    for (i = 0; i < k; i++, kept += size + 1) {
        uint8_t reason = wgl_show(m, kept, size);
        if (reason != WGL_OK)
            return reason;
        if (wgl_prediction(m) == kept[size])
            (*right)++;
    }
    return WGL_OK;
}

/* One learning step for each example of the batch. */
static uint8_t wgl_study(wgl_model_t *m, const uint8_t *batch, uint16_t n)
{
    uint32_t size = wgl_input_size(m, 0);
    uint16_t i;
    wgl_start(m, m->memory);
    for (i = 0; i < n; i++, batch += size + 1) {
        uint8_t reason = wgl_show(m, batch, size);
        if (reason == WGL_OK)
            reason = wgl_learn(m, batch[size]);
        if (reason != WGL_OK)
            return reason;
    }
    return WGL_OK;
}

/* The refusals in the order of DESIGN.md, section 13: WGL_E_START, then WGL_E_IO, then WGL_E_LEARN. */
static uint8_t wgl_guard_ready(const wgl_model_t *m, const uint8_t *batch, uint16_t n, const uint8_t *kept,
                               uint16_t k, const uint8_t *spare, const bool *accepted)
{
    if (m->file == NULL || m->memory == NULL)
        return WGL_E_START;
    if (m->n_inputs != 1)
        return WGL_E_IO;
    if (accepted == NULL || m->learn == NULL || spare == NULL || (n > 0 && batch == NULL) ||
        (k > 0 && kept == NULL))
        return WGL_E_LEARN;
    return WGL_OK;
}

uint8_t wgl_learn_guarded(wgl_model_t *m, const uint8_t *batch, uint16_t n, const uint8_t *kept, uint16_t k,
                          uint8_t *spare, bool *accepted)
{
    uint16_t before, after = 0;
    uint32_t bytes;
    uint8_t reason;
    reason = wgl_guard_ready(m, batch, n, kept, k, spare, accepted);
    if (accepted != NULL)
        *accepted = false;
    if (reason == WGL_OK)
        reason = wgl_score(m, kept, k, &before);
    if (reason != WGL_OK)
        return reason; /* nothing has been learned yet */
    bytes = wgl_learn_memory(m);
    memcpy(spare, m->learn, bytes);
    reason = wgl_study(m, batch, n);
    if (reason == WGL_OK)
        reason = wgl_score(m, kept, k, &after);
    if (reason == WGL_OK && after >= before)
        *accepted = true;
    else
        memcpy(m->learn, spare, bytes);
    m->ran = false; /* the activations are stale */
    return reason;
}
