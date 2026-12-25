"""Design credit, control advantages and pairwise surrogate supervision."""

import torch
from torch.nn import functional as F


def standardize(values):
    """Normalize using the sample standard deviation."""
    return (values - values.mean()) / (values.std() + 1e-8)


def gae(rewards, values, gamma=0.99, lam=0.95):
    """Finite-horizon GAE over [batch, time] with zero terminal bootstrap."""
    if rewards.shape != values.shape or rewards.ndim != 2:
        raise ValueError("GAE requires matching [batch, time] rewards and values.")
    advantage = torch.zeros_like(rewards)
    next_value = trace = 0.0
    for t in reversed(range(rewards.size(1))):
        delta = rewards[:, t] + gamma * next_value - values[:, t]
        trace = delta + gamma * lam * trace
        advantage[:, t] = trace
        next_value = values[:, t]
    return advantage, advantage + values


@torch.no_grad()
def credit(rewards, values):
    """Use temporal credit for control and a single group-relative score per design."""
    control_adv, targets = gae(rewards, values)
    scores = rewards.sum(1, keepdim=True)
    return standardize(control_adv), targets, standardize(scores)


def clipped_loss(logp, old_logp, advantage, epsilon=0.2):
    """A trajectory advantage broadcasts across its generated tokens only."""
    valid = advantage.shape == logp.shape or (
        logp.ndim == 2 and advantage.shape == (logp.size(0), 1)
    )
    if logp.shape != old_logp.shape or not valid:
        raise ValueError("Policy likelihoods and advantages are misaligned.")
    ratio = (logp - old_logp).exp()
    clipped = ratio.clamp(1 - epsilon, 1 + epsilon)
    return -torch.minimum(ratio * advantage, clipped * advantage).mean()


def rank_loss(scores, returns):
    """RankNet loss on all distinct unordered pairs, with ties removed."""
    i, j = torch.triu_indices(len(scores), len(scores), offset=1, device=scores.device)
    sign = (returns[i] - returns[j]).sign()
    valid = sign != 0
    if not valid.any():
        return None
    return F.softplus(-sign[valid] * (scores[i] - scores[j])[valid]).mean()
