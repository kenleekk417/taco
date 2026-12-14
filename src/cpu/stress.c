// Synthetic "tool" load for R1 experiments (stress-ng is not installed on devbox).
//   cpu: N threads of floating-point work that stays in registers (like a compiler's CPU use)
//   mem: N threads streaming a 256 MB buffer each (memory-bandwidth heavy, like large builds or data tools)
// Build: gcc -O2 -pthread -o stress src/cpu/stress.c
// Run:   ./stress cpu 8 30     (kind, threads, seconds)   -- optionally under taskset -c <cores>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int g_seconds;
static int g_mem;
static volatile double g_sink;

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static void *work(void *arg) {
    (void)arg;
    double end = now() + g_seconds;
    if (g_mem) {
        size_t n = (256u << 20) / sizeof(double);
        double *a = malloc(n * sizeof(double)), *b = malloc(n * sizeof(double));
        if (!a || !b) { perror("malloc"); return NULL; }
        for (size_t i = 0; i < n; i++) { a[i] = (double)i; b[i] = 0; }
        while (now() < end) {
            for (size_t i = 0; i < n; i++) b[i] = a[i] * 1.0000001 + b[i];
            g_sink += b[n / 2];
        }
        free(a); free(b);
    } else {
        double x = 1.0, y = 1.0000001;
        while (now() < end) {
            for (int i = 0; i < 1000000; i++) x = x * y + 1e-9;
            g_sink += x;
        }
    }
    return NULL;
}

int main(int argc, char **argv) {
    if (argc != 4 || (strcmp(argv[1], "cpu") && strcmp(argv[1], "mem"))) {
        fprintf(stderr, "usage: %s cpu|mem THREADS SECONDS\n", argv[0]);
        return 2;
    }
    g_mem = !strcmp(argv[1], "mem");
    int n = atoi(argv[2]);
    g_seconds = atoi(argv[3]);
    if (n <= 0) return 0;
    pthread_t *t = malloc(sizeof(pthread_t) * n);
    for (int i = 0; i < n; i++) pthread_create(&t[i], NULL, work, NULL);
    for (int i = 0; i < n; i++) pthread_join(t[i], NULL);
    free(t);
    return 0;
}
