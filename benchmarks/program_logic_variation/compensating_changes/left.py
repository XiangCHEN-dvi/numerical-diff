import numpy as np


def kernel(x):
    shifted = x + 1.0
    scaled = shifted * 2.0
    out = scaled - 2.0
    return out
