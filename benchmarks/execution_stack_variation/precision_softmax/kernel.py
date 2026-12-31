import numpy as np


def kernel(x):
    shifted = x - np.max(x)
    weights = np.exp(shifted)
    total = np.sum(weights, dtype=x.dtype)
    out = weights / total
    return out
