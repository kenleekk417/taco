/* Filler unit 2: gives make -j parallel compile work. */
#include <math.h>
double work2(int n) {
    double s = 0;
    for (int k = 1; k <= n; k++) s += sin((double)k * 2) / k;
    return s;
}
