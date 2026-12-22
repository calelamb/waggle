/* Written by `waggle probe make --time`. Times whole runs of one model with inputs of zeros. */
#include "probe.h"

static wgl_model_t model;

int main(void)
{
    const probe_sample_t *s = &probe_samples[0];
    char line[PROBE_LINE_BYTES];
    char *at;
    uint32_t r, best = 0xFFFFFFFFul;
    int ok;
    probe_calibrate();
    at = probe_number(probe_text(line, "waggle-probe-time 1 hz="), WAGGLE_PORT_HZ);
    at = probe_number(probe_text(at, " repeat="), probe_repeat);
    probe_number(probe_text(at, " bytes="), s->model_bytes);
    waggle_port_line(line);
    ok = probe_open(&model, s);
    for (r = 0; ok && r < probe_repeat; r++) {
        uint32_t start, took;
        uint8_t error;
        probe_load(&model, s);
        start = waggle_port_ticks();
        error = wgl_run(&model);
        took = probe_since(start);
        ok = error == WGL_OK && probe_crc_of_outputs(&model) == s->crc;
        if (took < best)
            best = took;
    }
    at = probe_number(probe_text(line, "ticks "), ok ? best : 0);
    probe_text(at, ok ? " 1" : " 0");
    waggle_port_line(line);
    waggle_port_line("end");
    return 0;
}
