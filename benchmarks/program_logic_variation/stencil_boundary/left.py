import numpy as np


def kernel(x):
    previous = np.roll(x, 1)
    following = np.roll(x, -1)
    out = previous - 2.0 * x + following
    return out
