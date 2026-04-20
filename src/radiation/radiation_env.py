import torch

def inject_seu(model, severity=0.01, seed=None):
    if seed is not None:
        torch.manual_seed(seed)

    with torch.no_grad():
        for p in model.parameters():
            mask = torch.rand_like(p) < severity
            noise = torch.randn_like(p) * 0.5
            p[mask] += noise[mask]



