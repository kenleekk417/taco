/* Filler unit 4: gives make -j parallel compile work. */
#include <math.h>
double work4(int n) {
    double s = 0;
    for (int k = 1; k <= n; k++) s += sin((double)k * 4) / k;
    return s;
}
