import torch


def kernel(x: torch.Tensor):
    out = (x - 30.0) * (5.0 / 9.0)
    return out
