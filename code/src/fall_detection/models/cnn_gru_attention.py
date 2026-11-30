import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelNorm(nn.Module):
    """Normalize channels independently at every timestep."""
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class CausalResidualBlock(nn.Module):
    def __init__(self, channels, kernel_size=3, dilation=1, dropout=0.2):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation

        self.conv1 = nn.Conv1d(
            channels, channels, kernel_size, dilation=dilation
        )
        self.norm1 = ChannelNorm(channels)

        self.conv2 = nn.Conv1d(
            channels, channels, kernel_size, dilation=dilation
        )
        self.norm2 = ChannelNorm(channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = x

        x = F.pad(x, (self.padding, 0))
        x = self.dropout(F.gelu(self.norm1(self.conv1(x))))

        x = F.pad(x, (self.padding, 0))
        x = self.norm2(self.conv2(x))

        return F.gelu(x + residual)


class CNNGRUAttention(nn.Module):
    def __init__(self, input_size=156, cnn_channels=64,
                 hidden_size=96, dropout=0.3):
        super().__init__()

        self.input_projection = nn.Conv1d(
            input_size, cnn_channels, kernel_size=1
        )
        self.input_norm = ChannelNorm(cnn_channels)

        self.temporal_cnn = nn.Sequential(
            CausalResidualBlock(cnn_channels, dilation=1, dropout=dropout),
            CausalResidualBlock(cnn_channels, dilation=2, dropout=dropout)
        )

        self.gru = nn.GRU(
            input_size=cnn_channels,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True
        )

        self.attention = nn.Sequential(
            nn.Linear(hidden_size, 48),
            nn.Tanh(),
            nn.Linear(48, 1)
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 2)
        )

    def forward(self, x):
        x = x.transpose(1, 2)
        x = F.gelu(self.input_norm(self.input_projection(x)))
        x = self.temporal_cnn(x)
        x = x.transpose(1, 2)

        sequence, _ = self.gru(x)

        weights = torch.softmax(
            self.attention(sequence).squeeze(-1), dim=1
        )
        context = torch.sum(sequence * weights.unsqueeze(-1), dim=1)
        last_state = sequence[:, -1, :]

        return self.classifier(torch.cat([context, last_state], dim=1))
