import numpy as np


def kernel(x):
    mean = np.mean(x, dtype=x.dtype)
    second_moment = np.mean(x * x, dtype=x.dtype)
    out = second_moment - mean * mean
    return out
