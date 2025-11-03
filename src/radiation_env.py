import torch
import random

def inject_seu(model, severity=0.001):
    """
    Randomly flips a small percentage of weights to simulate radiation damage.
    """
    with torch.no_grad():
        for param in model.parameters():
            tensor = param.data
            mask = (torch.rand_like(tensor) < severity)
            noise = torch.randn_like(tensor) * 0.1
            tensor[mask] += noise[mask]
    return model
