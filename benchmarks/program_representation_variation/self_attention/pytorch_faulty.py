import torch


def kernel(x: torch.Tensor):
    tokens = x.reshape(2, 2)
    scores = tokens @ tokens.T
    shifted = scores - torch.amax(scores, dim=1, keepdim=True)
    probabilities = torch.softmax(shifted, dim=1)
    out = (probabilities @ tokens).reshape(-1)
    return out
