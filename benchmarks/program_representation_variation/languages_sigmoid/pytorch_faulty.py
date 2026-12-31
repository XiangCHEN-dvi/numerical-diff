import torch


def kernel(x: torch.Tensor):
    exponential = torch.exp(x)
    out = 1.0 / (1.0 + exponential)
    return out
