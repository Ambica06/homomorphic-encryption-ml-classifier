import torch
import torch.nn as nn

class SquareActivation(nn.Module):
    def forward(self, x):
        return x*x

class HARNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(561, 64),
            SquareActivation(),
            nn.Linear(64, 32),
            SquareActivation(),
            nn.Linear(32, 6)
        )

    def forward(self, x):
        return self.network(x)