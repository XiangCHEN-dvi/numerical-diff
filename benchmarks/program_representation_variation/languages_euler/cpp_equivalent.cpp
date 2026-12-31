void kernel(const double *x, double *out, int n) {
    for (int i = 0; i < n; i++) {
        out[i] = 0.87890625 * x[i];
    }
}
