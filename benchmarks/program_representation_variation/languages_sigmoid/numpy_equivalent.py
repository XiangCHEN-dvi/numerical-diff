import numpy as np


def kernel(x):
    numerator = np.exp(x)
    denominator = 1.0 + numerator
    out = numerator / denominator
    return out
