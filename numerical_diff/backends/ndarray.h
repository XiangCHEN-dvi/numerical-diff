#ifndef NUMERICAL_DIFF_NDARRAY_H
#define NUMERICAL_DIFF_NDARRAY_H

#include <math.h>
#include <stdlib.h>

#define ND_ARRAY_CAPACITY 64

typedef struct {
    int rank;
    int rows;
    int cols;
    int size;
    double data[ND_ARRAY_CAPACITY];
} nd_array;

static inline void nd_require(int condition) {
    if (!condition) abort();
}

static inline nd_array nd_vector(const double *values, int size) {
    nd_require(size > 0 && size <= ND_ARRAY_CAPACITY);
    nd_array result = {1, size, 1, size, {0.0}};
    for (int i = 0; i < size; ++i) result.data[i] = values[i];
    return result;
}

static inline nd_array nd_matrix(nd_array value, int rows, int cols) {
    nd_require(value.size == rows * cols && rows > 0 && cols > 0);
    value.rank = 2;
    value.rows = rows;
    value.cols = cols;
    return value;
}

static inline nd_array nd_flatten(nd_array value) {
    value.rank = 1;
    value.rows = value.size;
    value.cols = 1;
    return value;
}

static inline void nd_same_shape(nd_array left, nd_array right) {
    nd_require(left.rank == right.rank && left.rows == right.rows &&
               left.cols == right.cols && left.size == right.size);
}

static inline nd_array nd_neg(nd_array value) {
    for (int i = 0; i < value.size; ++i) value.data[i] = -value.data[i];
    return value;
}

static inline nd_array nd_exp(nd_array value) {
    for (int i = 0; i < value.size; ++i) value.data[i] = exp(value.data[i]);
    return value;
}

static inline nd_array nd_add_scalar(nd_array value, double scalar) {
    for (int i = 0; i < value.size; ++i) value.data[i] += scalar;
    return value;
}

static inline nd_array nd_sub_scalar(nd_array value, double scalar) {
    return nd_add_scalar(value, -scalar);
}

static inline nd_array nd_mul_scalar(nd_array value, double scalar) {
    for (int i = 0; i < value.size; ++i) value.data[i] *= scalar;
    return value;
}

static inline nd_array nd_div_scalar(nd_array value, double scalar) {
    return nd_mul_scalar(value, 1.0 / scalar);
}

static inline nd_array nd_reciprocal(nd_array value) {
    for (int i = 0; i < value.size; ++i) value.data[i] = 1.0 / value.data[i];
    return value;
}

static inline nd_array nd_add(nd_array left, nd_array right) {
    nd_same_shape(left, right);
    for (int i = 0; i < left.size; ++i) left.data[i] += right.data[i];
    return left;
}

static inline nd_array nd_mul(nd_array left, nd_array right) {
    nd_same_shape(left, right);
    for (int i = 0; i < left.size; ++i) left.data[i] *= right.data[i];
    return left;
}

static inline nd_array nd_matmul(nd_array left, nd_array right) {
    nd_require(left.rank == 2 && right.rank == 2 && left.cols == right.rows);
    nd_require(left.rows * right.cols <= ND_ARRAY_CAPACITY);
    nd_array result = {2, left.rows, right.cols, left.rows * right.cols, {0.0}};
    for (int i = 0; i < left.rows; ++i) {
        for (int j = 0; j < right.cols; ++j) {
            for (int k = 0; k < left.cols; ++k) {
                result.data[i * result.cols + j] +=
                    left.data[i * left.cols + k] * right.data[k * right.cols + j];
            }
        }
    }
    return result;
}

static inline nd_array nd_transpose(nd_array value) {
    nd_require(value.rank == 2);
    nd_array result = {2, value.cols, value.rows, value.size, {0.0}};
    for (int i = 0; i < value.rows; ++i) {
        for (int j = 0; j < value.cols; ++j) {
            result.data[j * result.cols + i] = value.data[i * value.cols + j];
        }
    }
    return result;
}

static inline nd_array nd_subtract_row_max(nd_array value) {
    nd_require(value.rank == 2);
    for (int i = 0; i < value.rows; ++i) {
        double maximum = value.data[i * value.cols];
        for (int j = 1; j < value.cols; ++j) {
            double candidate = value.data[i * value.cols + j];
            if (candidate > maximum) maximum = candidate;
        }
        for (int j = 0; j < value.cols; ++j) {
            value.data[i * value.cols + j] -= maximum;
        }
    }
    return value;
}

static inline nd_array nd_normalize_rows(nd_array value) {
    nd_require(value.rank == 2);
    for (int i = 0; i < value.rows; ++i) {
        double total = 0.0;
        for (int j = 0; j < value.cols; ++j) total += value.data[i * value.cols + j];
        for (int j = 0; j < value.cols; ++j) value.data[i * value.cols + j] /= total;
    }
    return value;
}

static inline void nd_store(double *output, nd_array value) {
    for (int i = 0; i < value.size; ++i) output[i] = value.data[i];
}

#endif
