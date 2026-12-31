#include "ndarray.h"

void kernel(const double *x, double *out, int n) {
    nd_array a = nd_sub_scalar(nd_vector(x, n), 0.25);
    nd_array b = nd_mul(a, a);
    nd_array result = nd_mul_scalar(b, 0.5);
    nd_store(out, result);
}
