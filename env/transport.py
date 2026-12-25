import numpy as np

from .base import PDE, peak


class Transport(PDE):
    """Left-going transport on a grid of 50 state values."""

    weights = (3.69, 0.01, 0.97)

    def __init__(self, steps=30):
        nodes = 50
        super().__init__(steps, 32, nodes)
        x = self.x = np.linspace(0, 1, nodes, dtype=np.float32)
        self.target = 6 * peak(x, 0.3, 0.08) + 4 * peak(x, 0.7, 0.06) + 1

    def _initial_fields(self, design):
        edges = np.linspace(0, len(self.x), len(design) + 1, dtype=int)
        beta = np.repeat((design + 1) * 0.5 * 6 - 3, np.diff(edges))
        return 5 * (1 - self.x) + 1, beta

    def step(self, action):
        obs, reward, done, truncated, info = super().step(action)
        info["time"] = self.index * 0.008
        return obs, reward, done, truncated, info

    def _advance(self, a):
        # Each action advances the solver by one 0.008 s step.
        u = self.u
        u[:-1] += 0.008 * (np.diff(u) / 0.02 + self.beta[:-1] * u[:-1])
        u[-1] = a
