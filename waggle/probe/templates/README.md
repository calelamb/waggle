# A Waggle probe project

Written by `waggle probe make`. It runs the Waggle runtime on your chip, checks that the output bytes are the ones
the Python twin gives, and measures how long they take.

## This computer

    cc -std=c99 -Wall -Wextra -Werror -pedantic -O2 -I. -Iruntime \
        probe_main.c probe_common.c probe_programs.c port_host.c runtime/*.c -o probe
    ./probe > probe.log
    waggle probe read probe.log --name mychip --ram BYTES --file BYTES

`--ram` is what a program on the chip can use. `--file` is the largest model file you can store.

## Another chip

1. Write `port_mychip.c` with `waggle_port_ticks` (a 32-bit up counter) and `waggle_port_line` (one log line).
   `waggle_port.h` says what they do. Set up clocks and the serial line on the first call.
2. Compile with your chip's compiler, `port_mychip.c` instead of `port_host.c`, and `-DWAGGLE_PORT_HZ=RATE`.
3. Flash it, save what it prints, and give that file to `waggle probe read`.

## Defines

- None are needed on the command line for this computer. The runtime builds as plain C99.
- `_POSIX_C_SOURCE` is set inside `port_host.c`, because `-std=c99` hides `clock_gettime`. On macOS it also sets
  `_DARWIN_C_SOURCE`, to keep the nanosecond clock.
- `WAGGLE_PORT_HZ` is the tick rate of your port. It defaults to 1000000000 (nanoseconds).
- Build the runtime with the same flags, defines and kernels as your application. That is what gets measured.

## Good to know

- The programs and inputs are `const` arrays. Your toolchain has to put them in flash. `make --samples` makes the
  project smaller, `make --ram` keeps every sample's working memory under that many bytes.
- A sample counts only if its CRC matches. `waggle probe read` refuses a log with one that does not.
- The log starts with `waggle-probe` and ends with `end`. Boot messages around it are ignored.
