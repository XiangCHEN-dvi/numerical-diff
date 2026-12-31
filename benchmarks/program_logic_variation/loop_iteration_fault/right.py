import numpy as np


def kernel(x):
    state = np.copy(x)
    for step in range(3):
        state = state * 0.5 + 1.0 + (0.25 if step == 1 else 0.0)
    out = state * 2.0
    return out
