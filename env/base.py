"""Finite-difference environments with one fixed design per episode."""

import gymnasium as gym
import numpy as np


class PDE(gym.Env):
    """Shared scalar control, tracking reward and episode bookkeeping."""

    def __init__(self, steps, design_size, obs_size):
        if not isinstance(steps, (int, np.integer)) or steps < 1:
            raise ValueError("steps must be a positive integer.")
        self.steps = steps
        self.finished = True
        self.design_space = gym.spaces.Box(-1.0, 1.0, (design_size,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (obs_size,), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        design = (options or {}).get("design")
        if design is None:
            design = self.np_random.uniform(-1, 1, self.design_space.shape)
        design = np.asarray(design, dtype=np.float32)
        if not self.design_space.contains(design):
            raise ValueError(f"Expected a design in [-1, 1] with shape {self.design_space.shape}.")
        self.u, self.beta = self._initial_fields(design)
        self.design_l2 = float(np.mean(self.beta**2))
        self.finished = False
        self.index = 0
        self.previous = None
        self.total = 0.0
        return self._observe(), {"design": design.copy(), "design_l2": self.design_l2}

    def _observe(self):
        return self.u.copy()

    def step(self, action):
        if self.finished:
            raise gym.error.ResetNeeded("Call reset() before stepping.")
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if action.size != 1 or not np.isfinite(action[0]):
            raise ValueError("Expected a single finite action.")
        a = float(np.clip(action[0], -1, 1))
        self._advance(a)
        self.index += 1
        done = self.index == self.steps
        change = 0.0 if self.previous is None else (a - self.previous) ** 2
        self.previous = a

        if self.u.ndim == 1:
            # Exclude the directly controlled point from the tracking error.
            error = self.u - self.target
            error[-1] = 0
            effort = a**2
            failed = np.linalg.norm(self.u) >= 1e10
            penalty = -1e4
        else:
            error = self.u - self.target
            effort = ((a + 1) / 2) ** 2
            failed = np.max(np.abs(self.u)) >= 100
            penalty = -50.0

        failed = bool(failed or not np.isfinite(self.u).all())
        # On failure, tracking is undefined. Report zero and keep the other diagnostics.
        track = 0.0
        if not failed:
            if self.u.ndim == 1:
                # The controlled endpoint contributes zero and is excluded from the divisor.
                track = float((error**2).sum()) / (error.size - 1 + 1e-12)
            else:
                track = float(np.mean(error**2))
        w_ctrl, w_change, w_design = self.weights
        cost = track + w_ctrl * effort + w_change * change + w_design * self.design_l2
        reward = penalty if failed else -cost
        self.total += reward
        info = dict(track=track, ctrl=effort, dctrl=change, design_l2=self.design_l2)
        if done or failed:
            self.finished = True
            info["design_reward"] = self.total
        return self._observe(), reward, done, failed, info


def peak(x, center, width):
    return np.exp(-((x - center) ** 2) / width**2)
