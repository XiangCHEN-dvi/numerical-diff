import numpy as np


def kernel(x):
    average = np.mean(x)
    if average > 0.5:
        stage = x * 2.0
        out = stage + 1.0
    else:
        out = x - 1.0
    return out
