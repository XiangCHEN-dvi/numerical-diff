#include "ndarray.h"

void kernel(const double *x, double *out, int n) {
    nd_array tokens = nd_matrix(nd_vector(x, n), 2, 2);
    nd_array scores = nd_matmul(tokens, nd_transpose(tokens));
    nd_array scaled = nd_div_scalar(scores, sqrt(2.0));
    nd_array shifted = nd_subtract_row_max(scaled);
    nd_array weights = nd_exp(shifted);
    nd_array probabilities = nd_normalize_rows(weights);
    nd_array attended = nd_matmul(probabilities, tokens);
    nd_array result = nd_flatten(attended);
    nd_store(out, result);
}
