import numpy as np


def kernel(x):
    maximum = np.max(x)
    shifted = x - maximum
    weights = np.exp(shifted)
    total = np.sum(weights, dtype=x.dtype)
    out = weights / total
    return out
