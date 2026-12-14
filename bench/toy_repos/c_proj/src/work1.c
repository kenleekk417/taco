/* Filler unit 1: gives make -j parallel compile work. */
#include <math.h>
double work1(int n) {
    double s = 0;
    for (int k = 1; k <= n; k++) s += sin((double)k * 1) / k;
    return s;
}
