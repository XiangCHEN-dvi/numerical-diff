import numpy as np


def kernel(x):
    average = np.mean(x)
    if average > 10.0:
        branch = x + 1.0
    else:
        branch = -(x + 1.0)
    canonical = np.abs(branch)
    out = canonical * 2.0
    return out
