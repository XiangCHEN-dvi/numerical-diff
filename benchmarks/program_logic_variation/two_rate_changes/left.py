import numpy as np


def kernel(x):
    first = x * 0.1
    second = x * 0.05
    out = first + second
    return out
