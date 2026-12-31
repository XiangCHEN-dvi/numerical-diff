#include "ndarray.h"

void kernel(const double *x, double *out, int n) {
    nd_array a = nd_sub_scalar(nd_vector(x, n), 32.0);
    nd_array b = nd_mul_scalar(a, 5.0);
    nd_array result = nd_div_scalar(b, 9.0);
    nd_store(out, result);
}
