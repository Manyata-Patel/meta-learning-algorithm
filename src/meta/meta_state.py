

import torch

def extract_meta_state(model, distance):
    weights = torch.cat([p.view(-1) for p in model.parameters()])
    return torch.tensor([
        distance,
        weights.mean().item(),
        weights.std().item(),
        torch.norm(weights).item()
    ])