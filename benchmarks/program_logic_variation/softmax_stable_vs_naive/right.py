import numpy as np


def kernel(x):
    weights = np.exp(x)
    total = np.sum(weights)
    out = weights / total
    return out
