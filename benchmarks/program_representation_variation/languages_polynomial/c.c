#include "ndarray.h"

void kernel(const double *x, double *out, int n) {
    nd_array a = nd_sub_scalar(nd_mul_scalar(nd_vector(x, n), 1.5), 0.25);
    nd_array b = nd_add_scalar(nd_mul(a, nd_vector(x, n)), 0.75);
    nd_array result = nd_sub_scalar(nd_mul(b, nd_vector(x, n)), 2.0);
    nd_store(out, result);
}
