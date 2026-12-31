import numpy as np


def kernel(x):
    base = x * 1.0
    shifted = base - 1.0
    out = np.maximum(shifted, 0.0)
    return out
