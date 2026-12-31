import torch


def kernel(x: torch.Tensor):
    tokens = x.reshape(2, 2)
    scores = tokens @ tokens.T
    scaled = scores / (2.0 ** 0.5)
    shifted = scaled - torch.amax(scaled, dim=1, keepdim=True)
    weights = torch.exp(shifted)
    probabilities = weights / torch.sum(weights, dim=1, keepdim=True)
    attended = probabilities @ tokens
    out = attended.reshape(-1)
    return out
