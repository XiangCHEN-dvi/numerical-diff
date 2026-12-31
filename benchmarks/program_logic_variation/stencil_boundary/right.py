import numpy as np


def kernel(x):
    previous = np.concatenate((np.zeros_like(x[:1]), x[:-1]))
    following = np.concatenate((x[1:], np.zeros_like(x[:1])))
    out = previous - 2.0 * x + following
    return out
