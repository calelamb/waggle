/* Opens and runs every file of a pack. The file and the memory have exactly the right size and lie against
 * pages that nobody may touch, so the first byte outside ends the program, with or without AddressSanitizer
 * (which does not run everywhere).
 * Prints one line per file: what wgl_open said, and what wgl_run said (-1: not run).
 */
#define _DEFAULT_SOURCE 1
#define _DARWIN_C_SOURCE 1
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "waggle.h"

#define MOST_MEMORY (4ul << 20) /* a damaged header may ask for 16 MB twice; that only costs time */

static unsigned noise(uint32_t *seed)
{
    *seed = *seed * 1103515245u + 12345u;
    return (*seed >> 16) & 255u;
}

typedef struct {
    uint8_t *map, *bytes;
    size_t length;
} guarded_t;

/* n bytes that end (at_end) or begin right next to a page without any rights. */
static guarded_t guarded(size_t n, int at_end)
{
    size_t page = (size_t)sysconf(_SC_PAGESIZE), body = (n / page + 1) * page;
    guarded_t g;
    g.length = body + 2 * page;
    g.map = mmap(NULL, g.length, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (g.map == MAP_FAILED || mprotect(g.map + page, body, PROT_READ | PROT_WRITE) != 0) {
        perror("guarded");
        _exit(4);
    }
    g.bytes = at_end ? g.map + page + body - n : g.map + page;
    return g;
}

static int run_twice(wgl_model_t *m, uint32_t *seed)
{
    uint32_t j;
    int ran = -1, call;
    uint8_t i;
    for (call = 0; call < 2; call++) {
        for (i = 0; i < m->n_inputs; i++) {
            uint8_t *input = wgl_input(m, i);
            for (j = 0; j < wgl_input_size(m, i); j++) /* small values, so that tokens are often valid */
                input[j] = (uint8_t)(call ? noise(seed) : noise(seed) % 3);
        }
        ran = wgl_run(m);
        for (i = 0; i < m->n_outputs; i++) {
            const uint8_t *output = wgl_output(m, i);
            for (j = 0; j < wgl_output_size(m, i); j++)
                *seed += output[j]; /* read every byte */
        }
    }
    return ran;
}

/* Learning, where the file has something to learn: start, two steps, resume, then a block of noise. */
static void learn_twice(wgl_model_t *m, uint32_t *seed, int at_end)
{
    uint32_t size = wgl_learn_memory(m), j;
    guarded_t block;
    int step;
    if (size == 0 || size > MOST_MEMORY)
        return;
    block = guarded(size, at_end);
    if (wgl_learn_start(m, block.bytes) != WGL_OK)
        _exit(5);
    for (step = 0; step < 4; step++) {
        if (step == 2 && wgl_learn_resume(m, block.bytes) != WGL_OK)
            _exit(6); /* what a step leaves behind can always be resumed */
        if (wgl_run(m) == WGL_OK)
            (void)wgl_learn(m, (uint8_t)(noise(seed) % 3));
    }
    for (j = 0; j < size; j++)
        block.bytes[j] = (uint8_t)noise(seed);
    if (wgl_learn_resume(m, block.bytes) == WGL_OK && wgl_run(m) == WGL_OK)
        (void)wgl_learn(m, 0);
    munmap(block.map, block.length);
}

static void try_file(const uint8_t *data, uint32_t size, uint32_t *seed, int at_end, int *opened, int *ran)
{
    wgl_model_t m;
    guarded_t file = guarded(size, at_end), memory;
    memcpy(file.bytes, data, size);
    *ran = -1;
    *opened = wgl_open(&m, file.bytes, size);
    if (*opened == WGL_OK && wgl_memory(&m) <= MOST_MEMORY) {
        memory = guarded(wgl_memory(&m), at_end);
        wgl_start(&m, memory.bytes);
        *ran = run_twice(&m, seed);
        learn_twice(&m, seed, at_end);
        munmap(memory.map, memory.length);
    }
    munmap(file.map, file.length);
}

/* "selftest": reads one byte too far. It has to die, or the guard pages guard nothing. */
static int selftest(void)
{
    guarded_t g = guarded(100, 1);
    volatile uint8_t *p = g.bytes;
    return p[100] == 0 ? 0 : 1;
}

int main(int argc, char **argv)
{
    static uint8_t data[1ul << 20];
    FILE *pack;
    uint8_t length[4];
    uint32_t seed = 1;
    if (argc != 2)
        return 2;
    if (strcmp(argv[1], "selftest") == 0)
        return selftest();
    if ((pack = fopen(argv[1], "rb")) == NULL)
        return 2;
    while (fread(length, 1, 4, pack) == 4) {
        uint32_t size = length[0] | (uint32_t)length[1] << 8 | (uint32_t)length[2] << 16 | (uint32_t)length[3] << 24;
        int opened, ran, side;
        if (size > sizeof data || fread(data, 1, size, pack) != size)
            return 3;
        for (side = 0; side < 2; side++)
            try_file(data, size, &seed, side, &opened, &ran);
        printf("%d %d\n", opened, ran);
        fflush(stdout); /* so that the last line tells which file came before a crash */
    }
    fclose(pack);
    return 0;
}
