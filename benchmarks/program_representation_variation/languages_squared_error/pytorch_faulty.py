import torch


def kernel(x: torch.Tensor):
    error = x - 0.5
    squared = error * error
    out = 0.5 * squared
    return out
