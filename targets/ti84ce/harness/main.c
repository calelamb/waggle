/* Runs a list of models from flash on the eZ80 and leaves what happened in RAM. Driven by waggle/targets/ti84ce.py,
 * which also describes the two formats below (keep them in step with _ti84ce_jobs.py). There is no TI code here.
 *
 * Memory, in bare metal where nothing else runs:
 *   jobs      flash 0x100000: models and inputs stay in flash, as an archived AppVar would
 *   arena     LCD RAM 0xD40000, 153,600 bytes, used as plain RAM (same chip and wait states as the rest)
 *   results   RAM 0xD06000 to 0xD13FD8
 */
#include <stdint.h>
#include <string.h>

#include "wgl_internal.h"

#define JOBS ((const uint8_t *)0x100000)
#define RESULTS ((uint8_t *)0xD06000)
#define RESULTS_BYTES 0xDFD8u
#define ARENA ((uint8_t *)0xD40000)
#define ARENA_BYTES 0x25800ul

#define TIMER (*(volatile uint32_t *)0xF20000)       /* timer 1 */
#define CONTROL (*(volatile uint32_t *)0xF20030)

enum { TRACE = 1, OUTPUTS = 2, PROFILE = 4, OPEN_ONLY = 8 };
enum { TOO_BIG = 200, BAD_JOB = 201 };               /* harness reasons, beside the WGL_E_ ones */
#define DONE 0x57474C44ul                            /* written last */

typedef struct {
    uint8_t flags, calls;
    uint16_t repeat;
    uint32_t model_bytes, input_bytes;
    const uint8_t *model, *inputs;
} job_t;

static uint32_t used = 8;                            /* bytes of RESULTS: the mark and the timer overhead come first */
static bool full;
static uint32_t overhead;
static wgl_model_t model;

static void put(const void *p, uint32_t n)
{
    if (full || n > RESULTS_BYTES - used) {
        full = true;
        return;
    }
    memcpy(RESULTS + used, p, n);
    used += n;
}

static void put8(uint8_t v) { put(&v, 1); }
static void put32(uint32_t v) { put(&v, 4); }

/* The timer is stopped before it is read: while it counts, a carry can land between the four byte reads and give
   a value that is off by 256 or 65,536. So one measurement is restart(), the work, elapsed(). */
static void restart(void)
{
    CONTROL = 0;
    TIMER = 0;
    CONTROL = 1 | 1 << 9;                            /* on, processor clock, counting up */
}

static uint32_t elapsed(void)
{
    uint32_t took;
    CONTROL = 0;
    took = TIMER;
    return took > overhead ? took - overhead : 0;
}

static void load_inputs(const uint8_t *from)
{
    uint8_t i;
    for (i = 0; i < model.n_inputs; i++) {
        uint32_t n = wgl_input_size(&model, i);
        memcpy(wgl_input(&model, i), from, n);
        from += n;
    }
}

static void put_outputs(void)
{
    uint8_t i;
    for (i = 0; i < model.n_outputs; i++) {
        uint32_t n = wgl_output_size(&model, i);
        put32(n);
        put(wgl_output(&model, i), n);
    }
}

/* The bytes the operation just written. */
static void put_result(uint16_t i)
{
    wgl_op_t op;
    wgl_tensor_t t;
    (void)wgl_read_operation(&model, i, &op);
    (void)wgl_read_tensor(&model, op.out, &t);
    put32(t.bytes);
    put(ARENA + (t.kind == WGL_STATE ? model.arena_size : 0) + t.offset, t.bytes);
}

/* One operation at a time, to see what each leaves behind (TRACE) or what each costs (PROFILE). */
static void call_by_steps(const job_t *job, const uint8_t *inputs)
{
    uint16_t i, done = 0;
    uint32_t mark = used, total = 0;
    load_inputs(inputs);
    put8(0);
    put32(0);
    put("\0\0", 2);
    for (i = 0; i < model.n_ops; i++) {
        uint32_t took;
        bool more;
        restart();
        more = wgl_step(&model);
        took = elapsed();
        total += took;
        if (!more && wgl_error(&model) != WGL_OK)
            break;
        done++;
        if (job->flags & PROFILE)
            put32(took);
        if (job->flags & TRACE)
            put_result(i);
    }
    if (!full) {
        RESULTS[mark] = wgl_error(&model);
        memcpy(RESULTS + mark + 1, &total, 4);
        memcpy(RESULTS + mark + 5, &done, 2);
    }
}

/* The whole model `repeat` times. The inputs are copied again each time: the arena may have reused their bytes. */
static void call_whole(const job_t *job, const uint8_t *inputs)
{
    uint32_t total = 0;
    uint16_t r;
    uint8_t error = WGL_OK;
    for (r = 0; r < job->repeat && error == WGL_OK; r++) {
        load_inputs(inputs);
        restart();
        error = wgl_run(&model);
        total += elapsed();
    }
    put8(error);
    put32(total);
    put("\0\0", 2);
}

static uint8_t open_job(const job_t *job)
{
    uint32_t inputs = 0;
    uint8_t i, reason = wgl_open(&model, job->model, job->model_bytes);
    if (reason != WGL_OK || (job->flags & OPEN_ONLY))
        return reason;
    if (wgl_memory(&model) > ARENA_BYTES)
        return TOO_BIG;
    for (i = 0; i < model.n_inputs; i++)
        inputs += wgl_input_size(&model, i);
    if (inputs != job->input_bytes)
        return BAD_JOB;
    wgl_start(&model, ARENA);
    return WGL_OK;
}

static void run_job(const job_t *job)
{
    uint8_t call, reason = open_job(job);
    put8(reason);
    if (reason != WGL_OK || (job->flags & OPEN_ONLY))
        return;
    for (call = 0; call < job->calls; call++) {
        const uint8_t *inputs = job->inputs + call * job->input_bytes;
        if (job->flags & (TRACE | PROFILE))
            call_by_steps(job, inputs);
        else
            call_whole(job, inputs);
        if (job->flags & OUTPUTS)
            put_outputs();
    }
}

static const uint8_t *read_job(const uint8_t *p, job_t *job)
{
    job->flags = p[0];
    job->calls = p[1];
    job->repeat = wgl_rd16(p + 2);
    job->model_bytes = wgl_rd32(p + 4);
    job->input_bytes = wgl_rd32(p + 8);
    job->model = p + 12;
    job->inputs = job->model + job->model_bytes;
    return job->inputs + job->calls * job->input_bytes;
}

int main(void)
{
    const uint8_t *p = JOBS + 2;
    uint16_t i, count = wgl_rd16(JOBS);
    uint32_t mark = DONE;
    overhead = 0;
    restart();
    overhead = elapsed();                            /* what an empty measurement costs */
    for (i = 0; i < count; i++) {
        job_t job;
        p = read_job(p, &job);
        run_job(&job);
    }
    memcpy(RESULTS + 4, &overhead, 4);
    if (full)
        mark = 0;
    memcpy(RESULTS, &mark, 4);
    return 0;
}
