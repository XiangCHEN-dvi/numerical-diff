import numpy as np


def kernel(x):
    a = x - 0.25
    b = a * a
    out = 0.5 * b
    return out
