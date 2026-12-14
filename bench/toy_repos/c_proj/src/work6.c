/* Filler unit 6: gives make -j parallel compile work. */
#include <math.h>
double work6(int n) {
    double s = 0;
    for (int k = 1; k <= n; k++) s += sin((double)k * 6) / k;
    return s;
}
