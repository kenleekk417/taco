#include "stats.h"

double mean(const int *a, size_t n) {
    if (n == 0) return 0.0;
    long sum = 0;
    for (size_t i = 0; i < n; i++) sum += a[i];
    return (double)sum / n;
}

int max_value(const int *a, size_t n) {
    int m = a[0];
    for (size_t i = 1; i < n; i++)
        if (a[i] > m) m = a[i];
    return m;
}

/* BUG: should be strictly greater (>), not >= */
size_t count_above(const int *a, size_t n, int threshold) {
    size_t c = 0;
    for (size_t i = 0; i < n; i++)
        if (a[i] >= threshold) c++;
    return c;
}
