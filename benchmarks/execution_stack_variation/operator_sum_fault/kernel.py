import numpy as np


def kernel(x):
    shifted = x + np.asarray(0.25, dtype=x.dtype)
    total = np.sum(shifted, dtype=x.dtype)
    out = total / np.asarray(x.size, dtype=x.dtype)
    return out
