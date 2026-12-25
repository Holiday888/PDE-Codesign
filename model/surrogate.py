"""Predict candidate rankings before running expensive simulations."""

from itertools import chain

from torch import nn

from .layers import linear, mlp


class Surrogate(nn.Module):
    """Score each candidate with the detached design features of Eq. 10."""

    def __init__(self, design_features_extractor):
        super().__init__()
        self.design_features_extractor = design_features_extractor
        self.mlp_extractor = mlp(32, 3)
        self.reward_head = linear(256, 1, 1)

    def forward(self, design):
        features = self.design_features_extractor(design).detach()
        return self.reward_head(self.mlp_extractor(features)).squeeze(-1)

    def trainable_parameters(self):
        return list(chain(self.mlp_extractor.parameters(), self.reward_head.parameters()))
