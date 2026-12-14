/* Filler unit 5: gives make -j parallel compile work. */
#include <math.h>
double work5(int n) {
    double s = 0;
    for (int k = 1; k <= n; k++) s += sin((double)k * 5) / k;
    return s;
}
