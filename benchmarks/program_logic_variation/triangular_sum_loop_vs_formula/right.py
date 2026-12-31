import numpy as np


def kernel(x):
    n = np.asarray(x[0], dtype=x.dtype)
    out = np.asarray([n * (n + 1.0) / 2.0], dtype=x.dtype)
    return out
