#include <math.h>
#include <stdlib.h>

void kernel(const double *x, double *out, int n) {
    if (n != 4) { abort(); }
    double scores[4], weights[4], probabilities[4];
    for (int i = 0; i < 2; i++) {
        double peak = -1.0e300;
        for (int j = 0; j < 2; j++) {
            scores[2*i+j] = (x[2*i] * x[2*j] + x[2*i+1] * x[2*j+1]) / sqrt(2.0);
            if (scores[2*i+j] > peak) { peak = scores[2*i+j]; }
        }
        double total = 0.0;
        for (int j = 0; j < 2; j++) {
            weights[2*i+j] = exp(scores[2*i+j] - peak);
            total += weights[2*i+j];
        }
        for (int j = 0; j < 2; j++) {
            probabilities[2*i+j] = weights[2*i+j] / total;
        }
    }
    for (int i = 0; i < 2; i++) {
        for (int k = 0; k < 2; k++) {
            out[2*i+k] = probabilities[2*i] * x[k] + probabilities[2*i+1] * x[2+k];
        }
    }
}
