import numpy as np


def kernel(x):
    mean = np.mean(x)
    centered = x - mean
    out = np.mean(centered * centered)
    return out
