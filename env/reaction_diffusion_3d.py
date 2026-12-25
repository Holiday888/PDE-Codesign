import numpy as np

from .base import PDE


class ReactionDiffusion3D(PDE):
    """u_t = 0.05 Laplacian(u) + beta u + 3(a+1) with zero boundary values."""

    weights = (0.1, 0.02, 0.001)

    def __init__(self, steps=30):
        super().__init__(steps, 64, 512)
        x, y, z = np.mgrid[0:1:32j, 0:1:32j, 0:1:32j]
        r2 = (x - 0.66)**2 + (y - 0.4)**2 + (z - 0.5)**2
        self.target = (2 * np.exp(-r2 / (2 * 0.26**2))).astype(np.float32)
        idx = np.linspace(0, 31, 8).round().astype(int)
        self.sensors = np.ix_(idx, idx, idx)
        self.dx = 1 / 31
        stable_dt = 0.9 * self.dx**2 / (6 * 0.05)
        self.substeps = int(np.ceil((1 / steps) / stable_dt))
        self.dt = 1 / steps / self.substeps

    def _initial_fields(self, design):
        coarse = -2.1 + 1.9 * design.astype(float).reshape(4, 4, 4)
        beta = np.kron(coarse, np.ones((8, 8, 8))).astype(np.float32)
        u = np.zeros_like(beta)
        noise = self.np_random.standard_normal((30, 30, 30))
        u[1:-1, 1:-1, 1:-1] = 0.1 + (0.05 * noise).astype(np.float32)
        return u, beta

    def _observe(self):
        return self.u[self.sensors].ravel()

    def _advance(self, a):
        u = self.u
        c = u[1:-1, 1:-1, 1:-1]
        beta = self.beta[1:-1, 1:-1, 1:-1]
        for _ in range(self.substeps):
            laplacian = (
                (u[2:, 1:-1, 1:-1] - 2*c + u[:-2, 1:-1, 1:-1])
                + (u[1:-1, 2:, 1:-1] - 2*c + u[1:-1, :-2, 1:-1])
                + (u[1:-1, 1:-1, 2:] - 2*c + u[1:-1, 1:-1, :-2])
            ) / self.dx**2
            c += self.dt * (0.05 * laplacian + beta * c + 3 * (a + 1))
