#include <math.h>

void kernel(const double *x, double *out, int n) {
    for (int i = 0; i < n; i++) {
        double exponential = exp(x[i]);
        out[i] = exponential / (1.0 + exponential);
    }
}
