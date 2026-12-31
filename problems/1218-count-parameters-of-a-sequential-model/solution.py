import torch
import torch.nn as nn

def count_params():
    """Build Sequential(Linear(4,8), ReLU, Linear(8,2)) and return trainable param count.

    Returns:
        int: total number of trainable parameters
    """
    model = nn.Sequential(
        nn.Linear(4, 8),
        nn.ReLU(),
        nn.Linear(8, 2)
    )

    count = 0

    for param in model.parameters():
        if param.requires_grad:
            count += param.numel()

    return count

