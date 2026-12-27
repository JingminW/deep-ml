import torch

def dropout(x: torch.Tensor, p: float, training: bool) -> torch.Tensor:
    if not training or p == 0:
        return x
    else:
        if p == 1:
            return x * 0

        mask = torch.rand_like(x) >= p
        return (x * mask) / (1 - p)

