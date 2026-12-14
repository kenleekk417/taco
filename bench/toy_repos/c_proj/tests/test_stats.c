#include <stdio.h>
#include "../src/stats.h"

static int fails = 0;
#define CHECK(cond) do { if (!(cond)) { printf("FAIL: %s (line %d)\n", #cond, __LINE__); fails++; } else printf("ok:   %s\n", #cond); } while (0)

int main(void) {
    int a[] = {3, 7, 7, 1, 9};
    CHECK(mean(a, 5) == 5.4);
    CHECK(max_value(a, 5) == 9);
    CHECK(count_above(a, 5, 7) == 1);   /* only 9 is strictly above 7 */
    printf("%d failure(s)\n", fails);
    return fails ? 1 : 0;
}
