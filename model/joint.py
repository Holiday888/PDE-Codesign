"""Build all networks in a fixed order for reproducible initialization."""

from torch import nn

from env import make
from .control_critic import ControlCritic
from .control_policy import ControlPolicy
from .design_generator import DesignGenerator
from .surrogate import Surrogate


class Networks(nn.Module):
    def __init__(self, task):
        super().__init__()
        with make(task) as env:
            obs_dim = env.observation_space.shape[0]
            design_dim = env.design_space.shape[0]
        self.designer = DesignGenerator(design_dim)
        self.actor = ControlPolicy(obs_dim, design_dim)
        self.critic = ControlCritic(self.actor)
        self.ranker = Surrogate(self.actor.design_features_extractor)
        # Keep dropout off for matching sampling and update likelihoods.
        # Gradients are still enabled during the optimization step.
        self.eval()
