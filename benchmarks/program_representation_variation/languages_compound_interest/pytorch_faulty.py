import torch


def kernel(x: torch.Tensor):
    out = x * 1.01 * 1.02 * 1.01
    return out
