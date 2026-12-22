/* Runs a list of models from flash on the eZ80 and leaves what happened in RAM. Driven by waggle/targets/ti84ce.py,
 * which also describes the two formats below (keep them in step with _ti84ce_jobs.py and _ti84ce_learn.py).
 * There is no TI code here.
 *
 * A job either runs a model, or lets it learn: LEARN takes one run and one wgl_learn for each example, GUARD calls
 * wgl_learn_guarded. Such a job has calls = 1, and its one "call" holds all the examples (input bytes, then the
 * target byte); for GUARD each call of the runtime is n u16, k u16, the n batch examples and the k kept ones.
 *
 * Memory, in bare metal where nothing else runs:
 *   jobs      flash 0x100000: models and inputs stay in flash, as an archived AppVar would
 *   arena     LCD RAM 0xD40000, 153,600 bytes, used as plain RAM (same chip and wait states as the rest);
 *             a learning job has the model's memory, then the learn memory, then (GUARD) as much again as spare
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

enum { TRACE = 1, OUTPUTS = 2, PROFILE = 4, OPEN_ONLY = 8, LEARN = 16, GUARD = 32 };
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

static void put_block(const uint8_t *block, uint32_t n)
{
    put32(n);
    put(block, n);
}

/* One run and one learning step for each example. Leaves, for each: the two reasons and the two times, then the
   outputs (OUTPUTS) and the learn memory (TRACE); at the end the learn memory. */
static void learn_job(const job_t *job)
{
    uint8_t *block = ARENA + wgl_memory(&model);
    uint32_t bytes = wgl_learn_memory(&model), size = 0, left;
    const uint8_t *example = job->inputs;
    uint8_t i, reason = wgl_learn_start(&model, block);
    put8(reason);
    if (reason != WGL_OK)
        return;
    for (i = 0; i < model.n_inputs; i++)
        size += wgl_input_size(&model, i);
    for (left = job->input_bytes / (size + 1); left > 0; left--, example += size + 1) {
        uint8_t ran, learned;
        uint32_t run_cycles, learn_cycles;
        load_inputs(example);
        restart();
        ran = wgl_run(&model);
        run_cycles = elapsed();
        restart();
        learned = wgl_learn(&model, example[size]);
        learn_cycles = elapsed();
        put8(ran);
        put8(learned);
        put32(run_cycles);
        put32(learn_cycles);
        if (job->flags & OUTPUTS)
            put_outputs();
        if (job->flags & TRACE)
            put_block(block, bytes);
    }
    put_block(block, bytes);
}

/* Guarded calls, one after the other on the same learn memory. Leaves, for each: the reason, accepted, the time
   and the learn memory. */
static void guard_job(const job_t *job)
{
    uint8_t *block = ARENA + wgl_memory(&model);
    uint32_t bytes = wgl_learn_memory(&model), size = 0;
    const uint8_t *p = job->inputs, *end = p + job->input_bytes;
    uint8_t i, reason = wgl_learn_start(&model, block);
    put8(reason);
    if (reason != WGL_OK)
        return;
    for (i = 0; i < model.n_inputs; i++)
        size += wgl_input_size(&model, i);
    while (p < end) {
        uint16_t n = wgl_rd16(p), k = wgl_rd16(p + 2);
        const uint8_t *batch = p + 4, *kept = batch + n * (size + 1);
        bool accepted = false;
        uint32_t took;
        p = kept + k * (size + 1);
        restart();
        reason = wgl_learn_guarded(&model, batch, n, kept, k, block + bytes, &accepted);
        took = elapsed();
        put8(reason);
        put8(accepted);
        put32(took);
        put_block(block, bytes);
    }
}

/* Do the examples of a GUARD job end where the job does? */
static bool guards_fit(const job_t *job, uint32_t size)
{
    uint32_t at = 0;
    while (at + 4 <= job->input_bytes) {
        uint32_t examples = (uint32_t)wgl_rd16(job->inputs + at) + wgl_rd16(job->inputs + at + 2);
        at += 4 + examples * (size + 1);
    }
    return at == job->input_bytes;
}

static uint8_t open_job(const job_t *job)
{
    uint32_t inputs = 0, needed;
    bool fits;
    uint8_t i, reason = wgl_open(&model, job->model, job->model_bytes);
    if (reason != WGL_OK || (job->flags & OPEN_ONLY))
        return reason;
    needed = wgl_memory(&model);
    if (job->flags & (LEARN | GUARD))
        needed += wgl_learn_memory(&model) * (job->flags & GUARD ? 2 : 1);
    if (needed > ARENA_BYTES)
        return TOO_BIG;
    for (i = 0; i < model.n_inputs; i++)
        inputs += wgl_input_size(&model, i);
    if (job->flags & LEARN)
        fits = job->input_bytes % (inputs + 1) == 0;
    else if (job->flags & GUARD)
        fits = guards_fit(job, inputs);
    else
        fits = inputs == job->input_bytes;
    if (!fits)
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
    if (job->flags & LEARN) {
        learn_job(job);
        return;
    }
    if (job->flags & GUARD) {
        guard_job(job);
        return;
    }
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
