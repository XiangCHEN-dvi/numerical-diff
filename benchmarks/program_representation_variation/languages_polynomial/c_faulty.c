void kernel(const double *x, double *out, int n) {
    for (int i = 0; i < n; i++) {
        out[i] = 1.5*x[i]*x[i]*x[i] - 0.25*x[i]*x[i] + 0.75*x[i] - 1.0;
    }
}
