import numpy as np


def kernel(x):
    cubic = 1.5 * x * x * x
    quadratic = 0.25 * x * x
    linear = 0.75 * x
    out = cubic - quadratic + linear - 2.0
    return out
