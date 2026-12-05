"""Feature extraction network module."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import init


class MultiLayerPerceptron(nn.Module):
    """Multilayer perceptron for feature extraction."""

    output_dim = 256

    def __init__(self, input_size: int) -> None:
        super().__init__()
        hidden_sizes = (512, 512, 256)
        self.layers = nn.ModuleList()

        in_dim = input_size
        for out_dim in hidden_sizes:
            linear = nn.Linear(in_dim, out_dim)
            init.kaiming_normal_(linear.weight, mode="fan_in", nonlinearity="relu")
            init.constant_(linear.bias, 0.0)
            self.layers.append(
                nn.Sequential(linear, nn.LayerNorm(out_dim), nn.ReLU())
            )
            in_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for index, layer in enumerate(self.layers):
            if index == 1:
                x = layer(x) + x
            else:
                x = layer(x)
        return x
