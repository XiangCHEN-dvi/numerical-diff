import numpy as np


def kernel(x):
    out = 1.5 * np.power(x, 3) - 0.25 * np.square(x) + 0.75 * x - 2.0
    return out
