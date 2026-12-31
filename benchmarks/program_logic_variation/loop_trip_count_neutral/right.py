import numpy as np


def kernel(x):
    state = np.copy(x)
    for step in range(4):
        state = state + (0.0 if step == 3 else 1.0)
    out = state * 2.0
    return out
