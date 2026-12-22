/* The probe's port for a POSIX computer: nanoseconds from clock_gettime, the log on standard output. */
#define _POSIX_C_SOURCE 199309L /* -std=c99 hides clock_gettime without it */
#ifdef __APPLE__
#define _DARWIN_C_SOURCE        /* keeps CLOCK_MONOTONIC_RAW visible: macOS's CLOCK_MONOTONIC steps in microseconds */
#endif
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "waggle_port.h"

#ifdef CLOCK_MONOTONIC_RAW
#define PROBE_CLOCK CLOCK_MONOTONIC_RAW
#else
#define PROBE_CLOCK CLOCK_MONOTONIC
#endif

uint32_t waggle_port_ticks(void)
{
    struct timespec now;
    if (clock_gettime(PROBE_CLOCK, &now) != 0) {
        perror("waggle probe: clock_gettime");
        exit(1);
    }
    return (uint32_t)((uint64_t)now.tv_sec * 1000000000u + (uint64_t)now.tv_nsec);
}

void waggle_port_line(const char *line)
{
    puts(line);
}
