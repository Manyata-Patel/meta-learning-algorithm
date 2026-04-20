import torch
import copy

class TMRNavigation:
    def __init__(self, base_model):
        self.models = [
            copy.deepcopy(base_model),
            copy.deepcopy(base_model),
            copy.deepcopy(base_model)
        ]

    def forward(self, state):
        outputs = []
        for m in self.models:
            outputs.append(m(state))
        stacked = torch.stack(outputs)
        # Median vote
        return torch.median(stacked, dim=0).values

    def parameters(self):
        for m in self.models:
            for p in m.parameters():
                yield p



