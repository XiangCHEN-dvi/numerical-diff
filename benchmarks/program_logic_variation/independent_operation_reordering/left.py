import numpy as np


def kernel(x):
    shifted = x + 1.0
    scaled = x * 2.0
    out = shifted + scaled
    return out
