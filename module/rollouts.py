"""Batched, fixed-horizon rollouts for field designs."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass

import numpy as np
import torch

from env import make


@dataclass
class Rollout:
    # Always keep designs on axis 0 and control time on axis 1.
    designs: torch.Tensor
    observations: torch.Tensor
    actions: torch.Tensor
    log_probs: torch.Tensor
    rewards: torch.Tensor
    diagnostics: dict

    @property
    def scores(self):
        return self.rewards.sum(dim=1)


@torch.no_grad()
def simulate(task, designs, actor, *, seed, steps, workers=1):
    """Run one stochastic trajectory per selected design, preserving batch order."""
    def start(item):
        i, env, design = item
        return env.reset(seed=seed + i, options={"design": design})[0]

    def advance(item):
        env, action = item
        return env.step(action)

    fields = designs.cpu().numpy()
    keys = ("track", "ctrl", "dctrl", "design_l2")
    if task == "transport":
        keys += ("time",)
    with ExitStack() as stack:
        envs = [stack.enter_context(make(task, steps=steps)) for _ in fields]
        run = map
        if workers > 1:
            run = stack.enter_context(ThreadPoolExecutor(max_workers=workers)).map
        obs = list(run(start, zip(range(len(envs)), envs, fields)))
        trajectory = []
        diagnostics = {}
        for t in range(steps):
            state = torch.as_tensor(np.stack(obs), device=designs.device)
            actions, logp = actor(state, designs)
            results = run(advance, zip(envs, actions.cpu().numpy()))
            obs, rewards, done, truncated, infos = zip(*results)
            # GAE assumes complete trajectories. Stop before updating on a partial batch.
            if any(truncated) or any(d != (t == steps - 1) for d in done):
                raise RuntimeError(f"Unexpected termination at control step {t + 1}.")
            for key in keys:
                diagnostics.setdefault(key, []).append([info[key] for info in infos])
            trajectory.append((state, actions, logp, state.new_tensor(rewards)))
    diagnostics = {key: np.stack(rows, axis=1) for key, rows in diagnostics.items()}
    return Rollout(designs, *(torch.stack(xs, dim=1) for xs in zip(*trajectory)), diagnostics)
