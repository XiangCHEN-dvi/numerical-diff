import torch


def kernel(x: torch.Tensor):
    a = x - 0.25
    b = a * a
    out = 0.5 * b
    return out
