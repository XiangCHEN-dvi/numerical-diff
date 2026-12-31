#include "ndarray.h"

void kernel(const double *x, double *out, int n) {
    nd_array a = nd_neg(nd_vector(x, n));
    nd_array b = nd_exp(a);
    nd_array c = nd_add_scalar(b, 1.0);
    nd_array result = nd_reciprocal(c);
    nd_store(out, result);
}
