import numpy as np


def kernel(x):
    matrix = np.reshape(x, (2, 2))
    transform = np.asarray([[1.25, -0.5], [0.75, 2.0]], dtype=x.dtype)
    projected = np.matmul(matrix, transform)
    out = np.reshape(projected, (-1,))
    return out
