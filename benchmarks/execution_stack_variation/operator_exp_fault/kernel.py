import numpy as np


def kernel(x):
    negated = -x
    exponential = np.exp(negated)
    denominator = np.asarray(1.0, dtype=x.dtype) + exponential
    out = np.asarray(1.0, dtype=x.dtype) / denominator
    return out
