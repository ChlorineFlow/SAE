import torch
import torch.nn as nn


class LSTMClassifier(nn.Module):
    def __init__(self, n_in=27, hidden=64, layers=1, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden + 1, 1)

    def forward(self, x, delta):                    # x (B,72,27), delta (B,1)
        _, (h, _) = self.lstm(x)                    # h (layers, B, hidden)
        z = torch.cat([self.drop(h[-1]), delta], dim=1)
        return self.head(z)                         # logits (B,1); no sigmoid here