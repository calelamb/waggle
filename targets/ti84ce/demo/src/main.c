/* Runs the model in the AppVar WGLMODEL on every record of WGLDATA; shows accuracy and time per run.
 * [clear] leaves at any moment. See ../README.md. */
#include <fileioc.h>
#include <keypadc.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ti/screen.h>
#include <time.h>

#include "dataset.h"
#include "waggle.h"

typedef struct {
    uint16_t done, right;
    uint32_t ticks;          /* of the 32,768 Hz clock, inside wgl_run only */
} score_t;

static uint8_t lines;

static void say(const char *text)
{
    os_SetCursorPos(lines++, 0);
    os_PutStrFull(text);
}

static bool clear_pressed(void)
{
    kb_Scan();
    return kb_IsDown(kb_KeyClear);
}

static void wait_for_clear(void)
{
    say("[clear] to leave");
    while (!clear_pressed()) {
    }
}

/* The data of an AppVar where it lies (in the archive: in flash), or NULL. */
static const uint8_t *appvar(const char *name, uint16_t *size)
{
    const uint8_t *data = NULL;
    uint8_t handle = ti_Open(name, "r");
    if (handle) {
        *size = ti_GetSize(handle);
        data = ti_GetDataPtr(handle);
        ti_Close(handle);
    }
    return data;
}

/* false: a run failed, its reason is on the screen. */
static bool run_all(wgl_model_t *model, const wgd_t *set, uint8_t *memory, score_t *score)
{
    char text[27];
    uint16_t i;
    for (i = 0; i < set->count && !clear_pressed(); i++) {
        clock_t start;
        uint8_t reason;
        wgl_start(model, memory);            /* every record from an empty state */
        memcpy(wgl_input(model, 0), wgd_input(set, i), set->input_bytes);
        start = clock();
        reason = wgl_run(model);
        score->ticks += (uint32_t)(clock() - start);
        if (reason != WGL_OK) {
            sprintf(text, "run failed, reason %u", reason);
            say(text);
            return false;
        }
        score->done++;
        score->right += wgd_class(wgl_output(model, 0), wgl_output_size(model, 0)) == wgd_label(set, i);
    }
    return true;
}

static void show(const score_t *score)
{
    char text[27];
    uint32_t tenths;
    if (score->done == 0)
        return;
    sprintf(text, "right %u of %u", score->right, score->done);
    say(text);
    tenths = (uint32_t)score->right * 1000u / score->done;
    sprintf(text, "accuracy %lu.%lu%%", tenths / 10, tenths % 10);
    say(text);
    tenths = score->ticks / score->done * 10000u / 32768u;
    sprintf(text, "%lu.%lu ms per run", tenths / 10, tenths % 10);
    say(text);
}

static void demo(void)
{
    wgl_model_t model;
    wgd_t set;
    score_t score = { 0, 0, 0 };
    uint16_t model_size, data_size;
    const uint8_t *file = appvar("WGLMODEL", &model_size), *data = appvar("WGLDATA", &data_size);
    uint8_t reason, *memory;
    char text[27];
    if (file == NULL || data == NULL) {
        say(file == NULL ? "AppVar WGLMODEL missing" : "AppVar WGLDATA missing");
        return;
    }
    reason = wgl_open(&model, file, model_size);
    if (reason != WGL_OK) {
        sprintf(text, "model refused, reason %u", reason);
        say(text);
        return;
    }
    if (!wgd_open(&set, data, data_size) || model.n_inputs != 1 || model.n_outputs < 1 || wgl_input_size(&model, 0) != set.input_bytes) {
        say("data doesn't fit model");
        return;
    }
    memory = malloc(wgl_memory(&model) + 1);
    if (memory == NULL) {
        say("not enough RAM");
        return;
    }
    say("running...");
    if (run_all(&model, &set, memory, &score))
        show(&score);
    free(memory);
}

int main(void)
{
    os_ClrHome();
    demo();
    wait_for_clear();
    os_ClrHome();
    return 0;
}
