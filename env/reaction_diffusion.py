import numpy as np

from .base import PDE, peak


class ReactionDiffusion(PDE):
    """u_t = u_xx + beta(x) u, with u(0) = 0 and u(1) = 3a."""

    # Only control effort and action changes are penalized in addition to tracking.
    weights = (4.94, 0.23, 0.0)

    def __init__(self, steps=30):
        super().__init__(steps, 32, 101)
        x = self.x = np.linspace(0, 1, 101, dtype=np.float32)
        target = 2 + 9 * peak(x, 0.25, 0.05) + 5.5 * peak(x, 0.55, 0.08)
        target += 7.5 * peak(x, 0.8, 0.06)
        target += peak(x, 0.25, 0.12) * 1.2 * np.sin(18 * np.pi * x)
        target[0] = 0
        self.target = np.clip(target, 0.1, 15)

    def _initial_fields(self, design):
        knots = np.linspace(0, 1, len(design), dtype=np.float32)
        beta = np.interp(self.x, knots, (design + 1) * 2 - 2)
        u = 8 * (1 - self.x)
        u[0] = 0
        return u, beta.astype(np.float32)

    def _advance(self, a):
        dt, dx = 2e-5, 0.01
        u = self.u
        for _ in range(100):
            c = u[1:-1]
            diffusion = (dt / dx**2) * (u[:-2] - 2 * c + u[2:])
            u[1:-1] = c + diffusion + dt * self.beta[1:-1] * c
            u[-1] = 3 * a
