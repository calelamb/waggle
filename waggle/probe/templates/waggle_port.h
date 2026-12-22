/* What a chip has to supply for the probe: a rate and two functions.
 *
 * port_host.c is the port for a POSIX computer. For a chip, write port_<chip>.c, compile it instead of port_host.c,
 * and give the rate on the command line: -DWAGGLE_PORT_HZ=48000000. `waggle probe make` rewrites this file.
 */
#ifndef WAGGLE_PORT_H
#define WAGGLE_PORT_H

#include <stdint.h>

#ifndef WAGGLE_PORT_HZ
#define WAGGLE_PORT_HZ 1000000000ul /* ticks per second; port_host.c counts nanoseconds */
#endif

/* A free-running counter that goes up and wraps at 32 bits. */
uint32_t waggle_port_ticks(void);
/* Sends one line of the log, without its newline, to wherever you can save it. */
void waggle_port_line(const char *line);

#endif
