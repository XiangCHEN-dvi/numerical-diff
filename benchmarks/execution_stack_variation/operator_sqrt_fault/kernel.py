import numpy as np


def kernel(x):
    squared = x * x
    total = np.sum(squared, dtype=x.dtype)
    norm = np.sqrt(total)
    out = x / norm
    return out
