"""A scalar control policy conditioned on both state and design."""

import torch
from torch import nn
from torch.distributions import Normal

from .layers import Features, linear, mlp


class ControlPolicy(nn.Module):
    """Squashed Gaussian controller with an additive design shift."""

    def __init__(self, obs_dim, design_dim):
        super().__init__()
        self.obs_features_extractor = Features(linear(obs_dim, 256), nn.Tanh())
        self.design_features_extractor = Features(
            linear(design_dim, 64, 0.1), nn.ReLU(), linear(64, 32, 0.1), nn.Tanh()
        )
        self.design_projection = linear(32, 256, 0.1)
        self.mlp_extractor = mlp(256, 4)
        self.action_net = linear(256, 1, 0.01)
        self.log_std = nn.Parameter(torch.zeros(1))
        self.register_buffer("action_scale", torch.ones(1))
        self.register_buffer("action_bias", torch.zeros(1))

    def distribution(self, obs, design):
        shift = self.design_projection(self.design_features_extractor(design))
        features = self.obs_features_extractor(obs) + 0.1 * shift
        mean = self.action_net(self.mlp_extractor(features))
        return Normal(mean, self.log_std.clamp(-5, 1).exp())

    def _log_prob(self, dist, action):
        x = ((action - self.action_bias) / self.action_scale).clamp(-1 + 1e-6, 1 - 1e-6)
        jacobian = (1 - x.square() + 1e-6).log() + self.action_scale.log()
        raw = 0.5 * (x.log1p() - (-x).log1p())
        return (dist.log_prob(raw) - jacobian).sum(-1)

    def forward(self, obs, design, deterministic=False):
        dist = self.distribution(obs, design)
        raw = dist.mean if deterministic else dist.sample()
        action = raw.tanh().clamp(-1 + 1e-6, 1 - 1e-6) * self.action_scale + self.action_bias
        return action, self._log_prob(dist, action)

    def log_prob(self, obs, design, action):
        return self._log_prob(self.distribution(obs, design), action)
