#include "ndarray.h"

void kernel(const double *x, double *out, int n) {
    nd_array a = nd_mul_scalar(nd_vector(x, n), 1.01);
    nd_array b = nd_mul_scalar(a, 1.01);
    nd_array result = nd_mul_scalar(b, 1.01);
    nd_store(out, result);
}
