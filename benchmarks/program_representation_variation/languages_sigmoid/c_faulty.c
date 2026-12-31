#include <math.h>

void kernel(const double *x, double *out, int n) {
    for (int i = 0; i < n; i++) {
        out[i] = 1.0 / (1.0 + exp(x[i]));
    }
}
