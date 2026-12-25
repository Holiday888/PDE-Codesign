"""Shared initialization and dense layers for control and ranking."""

from math import sqrt

from torch import nn


def linear(inputs, outputs, gain=sqrt(2)):
    layer = nn.Linear(inputs, outputs)
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


def mlp(inputs, depth):
    layers = []
    for _ in range(depth):
        layers.extend((linear(inputs, 256), nn.ReLU()))
        inputs = 256
    return nn.Sequential(*layers)


class Features(nn.Module):
    """Encode observations or designs with a feed-forward network."""

    def __init__(self, *layers):
        super().__init__()
        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        return self.mlp(x)
