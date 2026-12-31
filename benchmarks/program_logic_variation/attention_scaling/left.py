import numpy as np


def kernel(x):
    scores = x @ x.T
    scaled = scores / np.sqrt(x.shape[1])
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    weights = np.exp(shifted)
    probabilities = weights / np.sum(weights, axis=1, keepdims=True)
    out = probabilities @ x
    return out
