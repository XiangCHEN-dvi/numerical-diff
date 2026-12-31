import numpy as np


def kernel(x):
    out = np.multiply(x - 32.0, 5.0 / 9.0)
    return out
