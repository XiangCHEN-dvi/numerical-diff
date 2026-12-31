import numpy as np


def kernel(x):
    a = x - 32.0
    b = a * 5.0
    out = b / 9.0
    return out
