import torch


def kernel(x: torch.Tensor):
    a = -0.5 * x
    b = x + 0.125 * a
    c = -0.5 * b
    out = b + 0.125 * c
    return out
