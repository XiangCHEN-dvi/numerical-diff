import numpy as np


def kernel(x):
    tokens = np.reshape(x, (2, 2))
    scores = np.einsum("ik,jk->ij", tokens, tokens)
    shifted = scores / np.sqrt(2.0)
    shifted = shifted - np.max(shifted, axis=1, keepdims=True)
    probabilities = np.exp(shifted)
    probabilities /= np.sum(probabilities, axis=1, keepdims=True)
    out = np.einsum("ij,jk->ik", probabilities, tokens).reshape(-1)
    return out
