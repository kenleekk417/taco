/* Filler unit 3: gives make -j parallel compile work. */
#include <math.h>
double work3(int n) {
    double s = 0;
    for (int k = 1; k <= n; k++) s += sin((double)k * 3) / k;
    return s;
}
