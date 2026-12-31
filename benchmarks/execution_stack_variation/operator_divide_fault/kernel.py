import numpy as np


def kernel(x):
    numerator = x * x + np.asarray(1.0, dtype=x.dtype)
    denominator = np.abs(x) + np.asarray(2.0, dtype=x.dtype)
    ratio = np.divide(numerator, denominator)
    out = ratio + np.asarray(0.5, dtype=x.dtype)
    return out
