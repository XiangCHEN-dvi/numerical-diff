import numpy as np


def kernel(x):
    a = -x
    b = np.exp(a)
    c = 1.0 + b
    out = 1.0 / c
    return out
