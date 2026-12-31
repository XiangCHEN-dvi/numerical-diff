import numpy as np


def kernel(x):
    scaled = x * 2.0
    shifted = x + 1.0
    out = shifted + scaled
    return out
