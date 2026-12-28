import torch

def layer_norm(x, gamma, beta, eps=1e-5):
    x_mean = torch.mean(x, dim = -1, keepdim = True)
    x_var = torch.var(x, dim = -1, keepdim = True, unbiased = False)
    x_norm = (x - x_mean) / torch.sqrt(x_var + eps)

    return gamma * x_norm + beta