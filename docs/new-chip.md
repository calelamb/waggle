# A new chip

Any chip with a C99 compiler can have what the TI-84 Plus CE has: proof that its runtime gives the twin's bytes, and
a cost model measured on it. One run gives both (DESIGN.md, section 16). The worked example below is an ordinary
computer. A chip differs in steps 2 to 4.

## The steps

1. **Write the project.**

       waggle probe make probe-host

   It holds the runtime's sources, 750 one-operation programs with their expected CRCs, and a port for POSIX
   computers. `--samples` sets the programs per operation and dtype (30). `--ram` caps the working memory of one
   sample (16384 bytes).

2. **Write the port.** Skip this on a computer. On a chip, write `port_mychip.c` with the two functions of
   `waggle_port.h`:

       uint32_t waggle_port_ticks(void);           /* a counter that goes up and wraps at 32 bits */
       void waggle_port_line(const char *line);    /* one line of the log, to a serial port or a buffer */

   Use the fastest counter you have. A cycle counter is best.

3. **Build it** with `port_host.c`, or with your port and `-DWAGGLE_PORT_HZ=RATE` (ticks per second):

       cd probe-host
       cc -std=c99 -Wall -Wextra -Werror -pedantic -O2 -I. -Iruntime \
           probe_main.c probe_common.c probe_programs.c port_host.c runtime/*.c -o probe

   Build the runtime the way your application does: same compiler, flags and kernels. That is what gets measured.

4. **Run it** and save what it prints.

       ./probe > probe.log

5. **Read the log.** Give the RAM a program can use and the largest model file you can store.

       waggle probe read probe.log --name host --ram 1000000000 --file 16777215 -o host.toml

   A sample with a wrong CRC stops this step and is named. That is a bug in the port or the runtime. Fix it first.

6. **Ask about a model.**

       waggle report MODEL.wgl --device host.toml

7. **Check the prediction once** on a model you care about, before you trust the table.

       waggle probe make timing --time MODEL.wgl

   Build it as in step 3 and run it. It prints `ticks T 1`: the fewest ticks of one run, and 1 if the bytes matched.

## The log

    waggle-probe 1 hz=1000000000 samples=750
    LINEAR I8 6 204 0 125 1
    ...
    run-overhead 0
    end

A sample line is `OP DTYPE outputs terms calls ticks ok`.

## The table

It has the schema of `waggle/devices/ti84ce.toml`. `clock_hz` is your timer's rate, so the report's "cycles" are
timer ticks. `file_bytes` is the largest model file. Each operation has `cycles = a + b·outputs + c·terms + d·calls`
and the fit's mean and worst error on its own samples.

## What the worked example showed

*Measured on an Apple M3 Max, macOS, Apple clang 17, `-O2`, 22 December 2026, load average 8 to 14.
`python experiments/probe_host.py --runs 3` repeats it. Ticks are nanoseconds.*

All 750 samples gave the twin's bytes, in each of three runs.

| Model | Predicted, run 1 | Measured, run 1 | Error in runs 1, 2, 3 |
|---|---|---|---|
| digits (3 operations) | 1,613 | 1,625 | -1%, -2%, +3% |
| next letter (9) | 9,293 | 7,250 | +28%, +27%, +51% |
| sine GRU (15) | 1,829 | 1,916 | -5%, -5%, +64% |

**A laptop is a poor chip to model.** The same binary of the next-letter model took about 7,250 ns in some launches
and about 10,000 ns in others. Operations take tens to thousands of nanoseconds, and the timer steps by about 42. Each
operation's fit has a mean error on its own samples: 10% for the median operation, 33% to 35% for the worst one.

Two more runs (LAB.md, W-020 and W-021) explain most of it. Each timed run is microseconds long, so a launch
measures whatever clock speed the processor happened to be at. With `--repeat 2000` the processor has time to speed
up, and two of the three models became steady (within 2% and 7% over 30 launches) and twice as fast. But then a
single small operation is shorter than one tick of the Mac's timer, so a quarter of the samples read 0 and the table
came out far too cheap.

So the probe is for chips with a fine timer and a fixed clock: a microcontroller with a cycle counter, as the
emulated eZ80 is. On a computer with caches, a changing clock and a coarse timer, treat its table as rough. Timing a
loop of runs and dividing would fix that; it is not built. No real microcontroller has been measured yet.

## If something goes wrong

| What you see | Why, and what to do |
|---|---|
| `the timer is too coarse` | Most samples ended before the counter moved. Use a faster counter. |
| `the log is cut off` | The line `end` is missing. Capture the whole run. |
| `refused: sample N ...` | Other bytes than the twin. Check the port, the compiler and your own kernels. |
| It does not fit in flash | Lower `--samples`. |
| It does not fit in RAM | Lower `--ram`. |
