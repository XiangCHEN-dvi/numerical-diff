import numpy as np


def kernel(x):
    phase = x * np.asarray(0.5, dtype=x.dtype)
    oscillation = np.sin(phase)
    out = oscillation * oscillation
    return out
