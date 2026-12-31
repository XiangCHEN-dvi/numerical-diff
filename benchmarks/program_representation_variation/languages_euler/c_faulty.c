void kernel(const double *x, double *out, int n) {
    for (int i = 0; i < n; ++i) {
        double a = -0.5 * x[i];
        double b = x[i] + 0.125 * a;
        double c = 0.5 * b;
        out[i] = b + 0.125 * c;
    }
}
