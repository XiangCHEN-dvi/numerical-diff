import numpy as np


def kernel(x):
    shifted = x + 2.0
    scaled = shifted * 2.0
    out = scaled - 4.0
    return out
