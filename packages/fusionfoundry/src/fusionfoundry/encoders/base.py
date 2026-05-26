from torch import Tensor
import torch.nn as nn


class ModalityEncoder(nn.Module):
    @property
    def output_dim(self) -> int:
        """Dimensionality of the output embedding."""

    def forward(self, x: Tensor) -> Tensor:
        pass
