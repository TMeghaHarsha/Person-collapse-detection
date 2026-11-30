import torch
from torch import nn


class GRUClassifier(nn.Module):
    def __init__(self, input_size=52, hidden_size=64, num_layers=2, dropout=0.3):
        super().__init__()

        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 2),
        )

    def forward(self, x):
        _, hidden = self.gru(x)
        return self.classifier(hidden[-1])
