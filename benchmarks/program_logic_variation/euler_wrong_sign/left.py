import numpy as np


def kernel(x):
    slope = -0.5 * x
    first = x + 0.125 * slope
    next_slope = -0.5 * first
    out = first + 0.125 * next_slope
    return out
