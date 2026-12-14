#ifndef STATS_H
#define STATS_H
#include <stddef.h>
double mean(const int *a, size_t n);
int max_value(const int *a, size_t n);
size_t count_above(const int *a, size_t n, int threshold);
#endif
