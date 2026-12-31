import numpy as np


def kernel(x):
    z = np.array(x, copy=True)
    for _ in range(60):
        f = z * z * z - 2 * z + 2
        df = 3 * z * z - 2
        z = z - f / df
    return z
