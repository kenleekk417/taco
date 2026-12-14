/* One test shard: a memory-bandwidth-heavy check (triad over large arrays), then the unit tests.
 * Usage: test_main <shard>; MB and REPS come from the environment (defaults below). */
#include <stdio.h>
#include <stdlib.h>
#include "../src/stats.h"
#include "../src/gen/gen.h"

int main(int argc, char **argv) {
    int shard = argc > 1 ? atoi(argv[1]) : 0;
    size_t mb = getenv("MB") ? (size_t)atol(getenv("MB")) : 256;
    int reps = getenv("REPS") ? atoi(getenv("REPS")) : 200;
    size_t n = mb * 1024 * 1024 / sizeof(double);
    double *a = malloc(n * sizeof *a), *b = malloc(n * sizeof *b), *c = malloc(n * sizeof *c);
    if (!a || !b || !c) {
        fprintf(stderr, "out of memory\n");
        return 2;
    }
    for (size_t i = 0; i < n; i++) {
        b[i] = (double)(i % 1000);
        c[i] = (double)(i % 7);
    }
    double sum = triad(a, b, c, n, 0.5 + shard, reps);
    printf("shard %d: triad %zu MB x %d, checksum %.1f, gen %u\n", shard, mb, reps, sum,
           gen_all((unsigned)shard));

    int fail = 0;
    double v[] = {1, 2, 3, 4, 5};
    if (count_above(v, 5, 3) != 2) {
        printf("FAIL count_above(v, 5, 3) = %zu, want 2\n", count_above(v, 5, 3));
        fail = 1;
    }
    if (count_above(v, 5, 0) != 5) {
        printf("FAIL count_above(v, 5, 0) = %zu, want 5\n", count_above(v, 5, 0));
        fail = 1;
    }
    free(a);
    free(b);
    free(c);
    if (!fail)
        printf("shard %d: all tests passed\n", shard);
    return fail;
}
