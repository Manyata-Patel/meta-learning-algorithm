import torch
import torch.nn as nn
import torch.optim as optim
import copy

class MetaPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, 32),
            nn.ReLU(),
            nn.Linear(32, 3)
        )

    def forward(self, x):
        return self.net(x)

class MetaAgent:
    def __init__(self, model):
        self.policy = MetaPolicy()
        self.opt = optim.Adam(self.policy.parameters(), 1e-3)
        self.checkpoint = copy.deepcopy(model.state_dict())

    def act(self, state):
        return torch.argmax(self.policy(state)).item()

    def learn(self, loss):
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()

    def restore(self, model, alpha=0.1):
        current = model.state_dict()

        for key in current:
            current[key] = (
                (1 - alpha) * current[key] +
                alpha * self.checkpoint[key]
            )

        model.load_state_dict(current)

    