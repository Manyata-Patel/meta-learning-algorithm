
import torch

def inject_seu(model, severity = 2.0, seed = None, min = 1):
    if seed is not None:
            torch.manual_seed(seed)
    with torch.no_grad():
         for p in model.parameters():
              num_elements = p.numel()
              num_flips = max(min, int(severity * num_elements))

              flat = p.view(-1)

              indices = torch.randint(0, num_elements, (num_flips,))

              flat[indices] *= (1 + torch.randn(num_flips) * severity)
              #flat[indices] = torch.randn(num_flips) * 10


    # with torch.no_grad():
    #      for p in model.parameters():
    #           mask = torch.rand_like(p) < severity
    #           noise = torch.randn_like(p) * 0.5
    #           p[mask] += noise[mask]



