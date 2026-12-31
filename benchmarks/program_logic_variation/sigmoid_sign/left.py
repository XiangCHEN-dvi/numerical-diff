import numpy as np


def kernel(x):
    negated = -x
    exponential = np.exp(negated)
    out = 1.0 / (1.0 + exponential)
    return out
