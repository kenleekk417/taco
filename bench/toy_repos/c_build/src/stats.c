#include "stats.h"

size_t count_above(const double *a, size_t n, double threshold) {
    size_t k = 0;
    for (size_t i = 0; i < n; i++)
        if (a[i] >= threshold)
            k++;
    return k;
}

double triad(double *a, const double *b, const double *c, size_t n, double s, int reps) {
    double sum = 0.0;
    for (int r = 0; r < reps; r++) {
        for (size_t i = 0; i < n; i++)
            a[i] = b[i] + s * c[i];
        sum += a[(size_t)r % n];
    }
    return sum;
}
