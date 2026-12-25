"""State values for generalized advantage estimation."""

from torch import nn

from .layers import linear, mlp


class ControlCritic(nn.Module):
    """Only the projection and value layers receive gradients from the critic loss."""

    def __init__(self, actor):
        super().__init__()
        self.features_extractor = actor.obs_features_extractor
        self.design_features_extractor = actor.design_features_extractor
        self.design_projection = linear(32, 256, 0.1)
        self.mlp_extractor = mlp(256, 4)
        self.value_head = linear(256, 1, 1)

    def forward(self, obs, design):
        state = self.features_extractor(obs).detach()
        features = self.design_features_extractor(design).detach()
        h = state + 0.1 * self.design_projection(features)
        return self.value_head(self.mlp_extractor(h)).squeeze(-1)

    def trainable_parameters(self):
        params = list(self.mlp_extractor.parameters()) + list(self.value_head.parameters())
        params.extend(self.design_projection.parameters())
        return params
