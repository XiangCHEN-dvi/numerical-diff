void kernel(const double *x, double *out, int n) {
    for (int i = 0; i < n; i++) {
        double square = x[i] * x[i];
        out[i] = 1.5 * square * x[i] - 0.25 * square + 0.75 * x[i] - 2.0;
    }
}
