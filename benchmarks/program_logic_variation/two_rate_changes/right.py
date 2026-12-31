import numpy as np


def kernel(x):
    first = x * 0.2
    second = x * 0.03
    out = first + second
    return out
