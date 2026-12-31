import torch


def kernel(x: torch.Tensor):
    out = 1.25 * x**3 - 0.25 * x**2 + 0.75 * x - 2.0
    return out
