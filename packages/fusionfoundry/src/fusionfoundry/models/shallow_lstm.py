import torch

from torch import nn


class ShallowLSTM(nn.Module):
    def __init__(
        self,
        input_dim: int,
        conv_dim: int = 64,
        conv_layers: int = 4,
        lstm_dim: int = 128,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.conv = nn.Sequential(
            [
                nn.Conv2d(
                    in_channels=input_dim, out_channels=conv_dim, kernel_size=(11, 1)
                )
                for _ in range(conv_layers)
            ]
        )

        self.lstm = nn.LSTM(input_size=conv_dim, hidden_size=lstm_dim, num_layers=1)
        self.cls = nn.Linear(in_features=lstm_dim, out_features=lstm_dim)

    def forward(self, x: torch.Tensor):
        return self.cls(self.lstm(self.conv(x)))
