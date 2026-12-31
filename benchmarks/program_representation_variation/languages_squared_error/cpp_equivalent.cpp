void kernel(const double *x, double *out, int n) {
    for (int i = 0; i < n; i++) {
        double error = x[i] - 0.25;
        out[i] = (error * error) / 2.0;
    }
}
