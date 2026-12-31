import numpy as np


def kernel(x):
    total = np.asarray(0.0, dtype=x.dtype)
    for i in range(1, int(x[0]) + 1):
        total = total + np.asarray(i, dtype=x.dtype)
    out = np.asarray([total], dtype=x.dtype)
    return out
