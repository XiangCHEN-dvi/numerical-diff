import torch


def kernel(x: torch.Tensor):
    a = -x
    b = torch.exp(a)
    c = 1.0 + b
    out = 1.0 / c
    return out
