import torch


def kernel(x: torch.Tensor):
    first = x + 0.125 * (-0.5 * x)
    out = first + 0.125 * (0.5 * first)
    return out
