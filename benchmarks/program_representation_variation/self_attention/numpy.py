import numpy as np


def kernel(x):
    tokens = np.reshape(x, (2, 2))
    scores = tokens @ tokens.T
    scaled = scores / np.sqrt(2.0)
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    weights = np.exp(shifted)
    probabilities = weights / np.sum(weights, axis=1, keepdims=True)
    attended = probabilities @ tokens
    out = attended.reshape(-1)
    return out
