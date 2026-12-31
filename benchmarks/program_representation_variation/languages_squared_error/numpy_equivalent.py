import numpy as np


def kernel(x):
    out = np.square(x - 0.25) / 2.0
    return out
