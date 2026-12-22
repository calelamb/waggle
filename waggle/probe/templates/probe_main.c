/* Written by `waggle probe make`. Times every one-operation program and checks its bytes. */
#include "probe.h"

static wgl_model_t model;

static void print_sample(const probe_sample_t *s, uint32_t ticks, int ok)
{
    char line[PROBE_LINE_BYTES];
    char *at = probe_text(line, s->op);
    at = probe_text(at, " ");
    at = probe_text(at, s->dtype);
    at = probe_number(probe_text(at, " "), s->outputs);
    at = probe_number(probe_text(at, " "), s->terms);
    at = probe_number(probe_text(at, " "), s->calls);
    at = probe_number(probe_text(at, " "), ticks);
    probe_text(at, ok ? " 1" : " 0");
    waggle_port_line(line);
}

/* The one operation, `probe_repeat` times from a fresh start; the fewest ticks count. */
static void measure(const probe_sample_t *s)
{
    uint32_t r, best = 0xFFFFFFFFul;
    int ok = probe_open(&model, s);
    for (r = 0; ok && r < probe_repeat; r++) {
        uint32_t start, took;
        probe_load(&model, s);
        start = waggle_port_ticks();
        (void)wgl_step(&model);
        took = probe_since(start);
        ok = wgl_error(&model) == WGL_OK && probe_crc_of_outputs(&model) == s->crc;
        if (took < best)
            best = took;
    }
    print_sample(s, ok ? best : 0, ok);
}

/* One run of the chain: the sum of its steps, or the whole of wgl_run. */
static uint32_t time_chain(int whole)
{
    uint32_t start, took, total = 0;
    probe_load(&model, &probe_chain);
    if (whole) {
        start = waggle_port_ticks();
        (void)wgl_run(&model);
        return probe_since(start);
    }
    do {
        int more;
        start = waggle_port_ticks();
        more = wgl_step(&model);
        took = probe_since(start);
        total += took;
        if (!more)
            break;
    } while (1);
    return total;
}

/* What wgl_run costs beside its operations. */
static void print_run_overhead(void)
{
    char line[PROBE_LINE_BYTES];
    uint32_t r, steps = 0xFFFFFFFFul, whole = 0xFFFFFFFFul;
    int ok = probe_open(&model, &probe_chain);
    for (r = 0; ok && r < probe_repeat; r++) {
        uint32_t a = time_chain(0);
        uint32_t b = time_chain(1);
        steps = a < steps ? a : steps;
        whole = b < whole ? b : whole;
    }
    probe_number(probe_text(line, "run-overhead "), ok && whole > steps ? whole - steps : 0);
    waggle_port_line(line);
}

int main(void)
{
    char line[PROBE_LINE_BYTES];
    char *at;
    uint32_t i;
    probe_calibrate();
    at = probe_number(probe_text(line, "waggle-probe 1 hz="), WAGGLE_PORT_HZ);
    probe_number(probe_text(at, " samples="), probe_count);
    waggle_port_line(line);
    for (i = 0; i < probe_count; i++)
        measure(&probe_samples[i]);
    print_run_overhead();
    waggle_port_line("end");
    return 0;
}
