import torch


def kernel(x: torch.Tensor):
    a = x - 32.0
    b = a * 5.0
    out = b / 9.0
    return out
