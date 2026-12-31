#include "ndarray.h"

void kernel(const double *x, double *out, int n) {
    nd_array a = nd_mul_scalar(nd_vector(x, n), -0.5);
    nd_array b = nd_add(nd_vector(x, n), nd_mul_scalar(a, 0.125));
    nd_array c = nd_mul_scalar(b, -0.5);
    nd_array result = nd_add(b, nd_mul_scalar(c, 0.125));
    nd_store(out, result);
}
