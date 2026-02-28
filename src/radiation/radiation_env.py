import torch
import random

def inject_seu(model, severity=0.01):
    with torch.no_grad():
        for p in model.parameters():
            mask = torch.rand_like(p) < severity
            p[mask] += torch.randn_like(p)[mask] * 0.5