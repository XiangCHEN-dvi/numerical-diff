import numpy as np


def kernel(x):
    center = np.mean(x, dtype=x.dtype)
    centered = x - center
    squared = centered * centered
    out = np.sum(squared, dtype=x.dtype)
    return out
