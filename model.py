# model.py
import torch
import torch.nn as nn

class SimpleANN(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1)   # logits (use BCEWithLogitsLoss)
        )

    def forward(self, x):
        return self.net(x).squeeze(dim=1)  # (batch,) 
