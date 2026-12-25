"""Collect a design batch, optimize both policies and fit the ranking model."""

from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from model.joint import Networks
from utils.config import Settings
from utils.rewards import save_rewards
from .objectives import clipped_loss, credit, rank_loss
from .rollouts import simulate


def step_optimizer(optimizer, loss):
    if loss is None:  # No strictly ordered pair in the current minibatch.
        return
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite joint training loss.")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(optimizer.param_groups[0]["params"], 0.5, error_if_nonfinite=True)
    optimizer.step()


class Trainer:
    def __init__(self, cfg, *, device="cpu", workers=1):
        self.cfg = cfg
        self.workers = workers
        self.epoch = 0
        torch.manual_seed(cfg.seed)
        self.nets = nets = Networks(cfg.task).to(device)
        # The actor owns the shared encoders. Each parameter has exactly one optimizer.
        groups = {
            "designer": (nets.designer.parameters(), 2e-4),
            "actor": (nets.actor.parameters(), 3e-4),
            "critic": (nets.critic.trainable_parameters(), 3e-4),
            "ranker": (nets.ranker.trainable_parameters(), 3e-4),
        }
        self.optimizers = {}
        self.schedulers = {}
        for name, (params, lr) in groups.items():
            optimizer = torch.optim.Adam(params, lr=lr)
            self.optimizers[name] = optimizer
            self.schedulers[name] = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, cfg.epochs, eta_min=0.01 * lr
            )

    @torch.no_grad()
    def collect(self):
        cfg, nets = self.cfg, self.nets
        designs, log_probs = nets.designer.sample(cfg.candidates)
        if self.epoch < cfg.warmup:
            mode = "random"
            idx = torch.randperm(cfg.candidates, device=designs.device)[:cfg.batch]
        else:
            mode = "topk"
            scores = nets.ranker(designs)
            if scores.shape != (cfg.candidates,) or not torch.isfinite(scores).all():
                raise ValueError("Expected one finite score per candidate.")
            idx = scores.topk(cfg.batch).indices
        batch = simulate(
            cfg.task, designs[idx], nets.actor, seed=cfg.seed + cfg.batch * self.epoch,
            steps=cfg.steps, workers=self.workers,
        )
        return batch, log_probs[idx], mode

    def update(self, batch, old_design_logp):
        cfg, nets = self.cfg, self.nets
        obs, designs = batch.observations, batch.designs
        # Align each [design, time] state with the same design before flattening.
        rows = designs[:, None, :].expand(-1, obs.size(1), -1)
        with torch.no_grad():
            values = nets.critic(obs.flatten(0, 1), rows.flatten(0, 1)).view_as(batch.rewards)
            advantage, target, design_advantage = credit(batch.rewards, values)

        # Reuse the rollout log probabilities in both optimization passes.
        for _ in range(2):
            order = torch.randperm(len(designs), device=designs.device)
            for idx in order.split(cfg.minibatch):
                x, z = obs[idx].flatten(0, 1), rows[idx].flatten(0, 1)
                actions = batch.actions[idx].flatten(0, 1)
                old_logp = batch.log_probs[idx].flatten()
                for _ in range(5):
                    value_loss = F.mse_loss(nets.critic(x, z), target[idx].flatten())
                    step_optimizer(self.optimizers["critic"], value_loss)
                    logp = nets.actor.log_prob(x, z, actions)
                    policy_loss = clipped_loss(logp, old_logp, advantage[idx].flatten())
                    step_optimizer(self.optimizers["actor"], policy_loss)

                d = designs[idx]
                design_loss = clipped_loss(
                    nets.designer.log_prob(d), old_design_logp[idx], design_advantage[idx]
                )
                step_optimizer(self.optimizers["designer"], design_loss)
                step_optimizer(self.optimizers["ranker"], rank_loss(nets.ranker(d), batch.scores[idx]))

        for name, scheduler in self.schedulers.items():
            if self.optimizers[name].state:
                scheduler.step()
        self.epoch += 1

    def run_epoch(self, reward_dir):
        batch, old, mode = self.collect()
        self.update(batch, old)
        save_rewards(batch, Path(reward_dir) / "rewards" / f"{self.epoch:04d}.csv")
        scores = batch.scores
        return dict(epoch=self.epoch, selection=mode, mean=scores.mean().item(),
                    std=scores.std(unbiased=False).item(), best=scores.max().item(),
                    simulations=len(scores), control_steps=batch.rewards.numel())

    def save(self, path):
        """Atomically replace a complete checkpoint after an epoch."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        data = dict(settings=asdict(self.cfg), epoch=self.epoch, networks=self.nets.state_dict(),
                    optimizers={k: v.state_dict() for k, v in self.optimizers.items()},
                    schedulers={k: v.state_dict() for k, v in self.schedulers.items()},
                    cpu_rng=torch.get_rng_state())
        device = next(self.nets.parameters()).device
        if device.type == "cuda":
            data["cuda_rng"] = torch.cuda.get_rng_state(device)
        torch.save(data, tmp)
        tmp.replace(path)

    @classmethod
    def resume(cls, path, *, device="cpu", workers=1):
        data = torch.load(path, map_location="cpu", weights_only=True)
        cfg = Settings.from_saved(**data["settings"])
        trainer = cls(cfg, device=device, workers=workers)
        trainer.nets.load_state_dict(data["networks"])
        for name in trainer.optimizers:
            trainer.optimizers[name].load_state_dict(data["optimizers"][name])
            trainer.schedulers[name].load_state_dict(data["schedulers"][name])
        trainer.epoch = data["epoch"]
        torch.set_rng_state(data["cpu_rng"])
        if "cuda_rng" in data and torch.device(device).type == "cuda":
            torch.cuda.set_rng_state(data["cuda_rng"], device)
        return trainer
