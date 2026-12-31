import numpy as np


def kernel(x):
    estimate = np.array(x, copy=True)
    one = np.asarray(1.0, dtype=x.dtype)
    for _ in range(8):
        estimate = estimate + one
    out = estimate
    return out
