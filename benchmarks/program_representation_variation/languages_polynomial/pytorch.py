import torch


def kernel(x: torch.Tensor):
    a = 1.5 * x - 0.25
    b = a * x + 0.75
    out = b * x - 2.0
    return out
