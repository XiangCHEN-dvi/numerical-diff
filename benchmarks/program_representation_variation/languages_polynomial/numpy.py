import numpy as np


def kernel(x):
    a = 1.5 * x - 0.25
    b = a * x + 0.75
    out = b * x - 2.0
    return out
