#ifndef STATS_H
#define STATS_H
#include <stddef.h>
/* Number of elements strictly greater than threshold. */
size_t count_above(const double *a, size_t n, double threshold);
/* Triad a[i] = b[i] + s * c[i] over the arrays, reps times; returns a checksum. */
double triad(double *a, const double *b, const double *c, size_t n, double s, int reps);
#endif
