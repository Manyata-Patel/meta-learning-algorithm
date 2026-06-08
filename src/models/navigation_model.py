import torch
import torch.nn as nn


class NavigationNet(nn.Module):

    def __init__(self):

        super().__init__()

        self.net = nn.Sequential(

            nn.Linear(6, 128),
            nn.ReLU(),

            nn.Linear(128, 128),
            nn.ReLU(),

            nn.Linear(128, 2),

            nn.Tanh()
        )

    def forward(self, x):

        return self.net(x)
