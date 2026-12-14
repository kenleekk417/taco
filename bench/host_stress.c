/* Stressors that each load one shared resource of the host (R3; configs/host_contention.yaml).
 *
 *   gcc -O2 -pthread -o bench/host_stress bench/host_stress.c
 *   bench/host_stress spin   N [SECONDS]   integer work in registers: an execution unit, no memory
 *   bench/host_stress llc    N [SECONDS]   random reads over a buffer the size of the L3 cache, split
 *                                          between the N threads: fills the L3, little DRAM traffic
 *   bench/host_stress stream N [SECONDS]   STREAM triad a = b + s * c over 3 x 128 MiB per thread:
 *                                          DRAM bandwidth
 *
 * N threads, until SECONDS (default: run until killed). On SIGTERM or at the end it prints what one
 * second did (spin: loop steps, llc: ns per read, stream: GB/s), so a job can check that a stressor
 * loads what it claims (bench/queue: `host_stress stream 4 5` before the measured runs).
 * Placement is the caller's (taskset -c), as for the other tools of bench/tool_slowdown.py.
 */
#define _GNU_SOURCE
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static volatile sig_atomic_t stop_flag = 0;
static void on_signal(int s) { (void)s; stop_flag = 1; }

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

typedef struct {
    int mode, id;
    size_t bytes;            /* llc: this thread's part of the buffer; stream: one array */
    volatile double work;    /* spin: steps, llc: reads, stream: bytes moved */
    uint64_t sink;
} job_t;

enum { SPIN, LLC, STREAM };

static size_t l3_bytes(void) {
    /* sysfs cache index3 of CPU 0, e.g. "14080K"; 16 MiB if it cannot be read */
    FILE *f = fopen("/sys/devices/system/cpu/cpu0/cache/index3/size", "r");
    size_t kb = 16384;
    if (f) {
        unsigned long v;
        if (fscanf(f, "%lu", &v) == 1) kb = v;
        fclose(f);
    }
    return kb * 1024;
}

static void *run(void *arg) {
    job_t *j = arg;
    if (j->mode == SPIN) {
        uint64_t x = 88172645463325252ULL + j->id, steps = 0;
        while (!stop_flag) {
            for (int i = 0; i < 4096; i++) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; }
            steps += 4096;
            j->work = (double)steps;
        }
        j->sink = x;
    } else if (j->mode == LLC) {
        /* a random cycle through the buffer, one 64-byte line per step: every read depends on the
           one before, so the thread misses L1/L2 every time and keeps its lines in the L3 */
        size_t n = j->bytes / 64;
        if (n < 2) n = 2;
        uint64_t *buf = aligned_alloc(64, n * 64);
        size_t *perm = malloc(n * sizeof(size_t));
        if (!buf || !perm) { perror("llc alloc"); exit(1); }
        for (size_t i = 0; i < n; i++) perm[i] = i;
        uint64_t r = 0x9E3779B97F4A7C15ULL + j->id;
        for (size_t i = n - 1; i > 0; i--) {
            r ^= r << 13; r ^= r >> 7; r ^= r << 17;
            size_t k = r % (i + 1), t = perm[i]; perm[i] = perm[k]; perm[k] = t;
        }
        for (size_t i = 0; i < n; i++) buf[perm[i] * 8] = perm[(i + 1) % n] * 8;
        free(perm);
        uint64_t p = 0, reads = 0;
        while (!stop_flag) {
            for (int i = 0; i < 4096; i++) p = buf[p];
            reads += 4096;
            j->work = (double)reads;
        }
        j->sink = p;
        free(buf);
    } else {
        size_t n = j->bytes / sizeof(double);
        double *a = malloc(n * sizeof(double)), *b = malloc(n * sizeof(double)), *c = malloc(n * sizeof(double));
        if (!a || !b || !c) { perror("stream alloc"); exit(1); }
        for (size_t i = 0; i < n; i++) { a[i] = 0; b[i] = 1; c[i] = 2; }
        double moved = 0;
        while (!stop_flag) {
            for (size_t i = 0; i < n && !stop_flag; i++) a[i] = b[i] + 3.0 * c[i];
            moved += 3.0 * n * sizeof(double);
            j->work = moved;
        }
        j->sink = (uint64_t)a[n / 2];
        free(a); free(b); free(c);
    }
    return NULL;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s spin|llc|stream THREADS [SECONDS]\n", argv[0]);
        return 2;
    }
    int mode = !strcmp(argv[1], "spin") ? SPIN : !strcmp(argv[1], "llc") ? LLC
             : !strcmp(argv[1], "stream") ? STREAM : -1;
    int n = atoi(argv[2]);
    double seconds = argc > 3 ? atof(argv[3]) : 0;
    if (mode < 0 || n < 1) {
        fprintf(stderr, "bad mode or thread count\n");
        return 2;
    }
    signal(SIGTERM, on_signal);
    signal(SIGINT, on_signal);
    size_t part = mode == LLC ? l3_bytes() / n : (size_t)128 << 20;
    job_t *jobs = calloc(n, sizeof(job_t));
    pthread_t *th = calloc(n, sizeof(pthread_t));
    for (int i = 0; i < n; i++) {
        jobs[i] = (job_t){.mode = mode, .id = i, .bytes = part};
        pthread_create(&th[i], NULL, run, &jobs[i]);
    }
    /* measure one second after a one-second start (the llc buffer and the stream arrays are filled) */
    sleep(1);
    double w0 = 0, t0 = now();
    for (int i = 0; i < n; i++) w0 += jobs[i].work;
    sleep(1);
    double w1 = 0, t1 = now();
    for (int i = 0; i < n; i++) w1 += jobs[i].work;
    double rate = (w1 - w0) / (t1 - t0);
    if (mode == SPIN)
        fprintf(stderr, "host_stress spin x%d: %.3g steps/s\n", n, rate);
    else if (mode == LLC)
        fprintf(stderr, "host_stress llc x%d: %.1f ns per read per thread (buffer %.1f MiB in all)\n",
                n, rate > 0 ? 1e9 * n / rate : -1.0, part * (double)n / (1 << 20));
    else
        fprintf(stderr, "host_stress stream x%d: %.1f GB/s\n", n, rate / 1e9);
    while (!stop_flag && (seconds <= 0 || now() - t0 + 1 < seconds)) usleep(100000);
    stop_flag = 1;
    for (int i = 0; i < n; i++) pthread_join(th[i], NULL);
    return 0;
}
