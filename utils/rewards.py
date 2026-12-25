"""Save per-design rewards at control times alongside the measured quantities."""

import csv

import numpy as np


def save_rewards(batch, path):
    rewards = batch.rewards.double().cpu().numpy()
    actions = batch.actions.cpu().numpy()
    data = batch.diagnostics
    columns = {"reward": rewards, "cumulative_reward": rewards.cumsum(1)}
    columns.update(action=actions[:, :, 0], **data)
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sample", "step", *columns])
        for i, t in np.ndindex(rewards.shape):
            writer.writerow([i, t + 1, *(x[i, t] for x in columns.values())])
    temp.replace(path)
