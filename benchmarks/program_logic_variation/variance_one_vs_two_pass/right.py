import numpy as np


def kernel(x):
    mean = np.mean(x)
    second_moment = np.mean(x * x)
    out = second_moment - mean * mean
    return out
