import torch
import torch.nn as nn


class NavigationNet(nn.Module):

    def __init__(self):

        super().__init__()

        # Done/refined with knowledge from MIT 6.S191
        self.net = nn.Sequential(

            nn.Linear(6, 256),
            nn.ReLU(),

            nn.Linear(256, 256),
            nn.ReLU(),

            nn.Linear(256, 128),
            nn.ReLU(),

            nn.Linear(128, 2),

            nn.Tanh()
        )

    def forward(self, x):

        return self.net(x)