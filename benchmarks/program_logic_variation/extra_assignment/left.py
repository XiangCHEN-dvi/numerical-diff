import numpy as np


def kernel(x):
    shifted = x + 1.0
    out = shifted * 2.0
    return out
