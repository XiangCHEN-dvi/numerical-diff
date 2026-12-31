void kernel(const double *x, double *out, int n) {
    for (int i = 0; i < n; i++) {
        out[i] = (x[i] - 32.0) * 0.5;
    }
}
