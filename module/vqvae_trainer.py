"""Train the geometry tokenizer and track the best held-out objective."""

import torch
from torch.utils.data import DataLoader

from model.vqvae import VQVAE


def run_epoch(model, loader, optimizer=None, scheduler=None):
    """Only training batches update the EMA codebook and network parameters."""
    training = optimizer is not None
    model.train(training)
    device = next(model.parameters()).device
    totals = {}
    with torch.set_grad_enabled(training):
        for batch in loader:
            metrics = model(batch.to(device))
            if not torch.isfinite(metrics["loss"]):
                raise FloatingPointError("Non-finite VQ-VAE loss.")
            if training:
                optimizer.zero_grad(set_to_none=True)
                metrics["loss"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
            for name, value in metrics.items():
                totals[name] = totals.get(name, 0.0) + value.detach().double()
    # Average batches equally, including a shorter final batch.
    return {name: value.item() / len(loader) for name, value in totals.items()}


def save_checkpoint(state, path):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


class VQVAETrainer:
    def __init__(self, train, validation, settings, device):
        self.settings = {**settings, "objective": "geometry"}
        self.device = torch.device(device)
        torch.manual_seed(settings["seed"])
        self.model = VQVAE().to(self.device)
        self.train = DataLoader(train, settings["batch_size"], shuffle=True)
        self.validation = DataLoader(validation, settings["batch_size"])
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=2e-4, betas=(0.9, 0.95), weight_decay=1e-4
        )
        steps = len(self.train) * settings["epochs"]
        if steps > 2:
            # At least two warm-up steps keep the short-run schedule well-defined.
            self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
                self.optimizer, max_lr=2e-4, total_steps=steps, pct_start=max(0.05, 2 / steps),
                div_factor=10, final_div_factor=1000,
            )
        else:
            self.scheduler = torch.optim.lr_scheduler.ConstantLR(self.optimizer, factor=1.0)
        self.epoch = 0
        self.best = float("inf")
        self.stale = 0

    def run_epoch(self, output):
        metrics = run_epoch(self.model, self.train, self.optimizer, self.scheduler)
        self.epoch += 1
        report = {"epoch": self.epoch, "train": metrics}
        if self.epoch % 5 == 0 or self.epoch == self.settings["epochs"]:
            validation = run_epoch(self.model, self.validation)
            report["validation"] = validation
            self.stale += 1
            if validation["loss"] < self.best:
                self.best = validation["loss"]
                self.stale = 0
                save_checkpoint({
                    "model_state_dict": self.model.state_dict(), "epoch": self.epoch,
                    "settings": self.settings, "validation": validation,
                }, output / "best.pt")
        return report

    def save(self, path):
        state = {
            "model_state_dict": self.model.state_dict(), "settings": self.settings,
            "optimizer": self.optimizer.state_dict(), "scheduler": self.scheduler.state_dict(),
            "epoch": self.epoch, "best": self.best, "stale": self.stale,
            "cpu_rng": torch.get_rng_state(),
        }
        if self.device.type == "cuda":
            state["cuda_rng"] = torch.cuda.get_rng_state(self.device)
        save_checkpoint(state, path)

    def restore(self, state):
        if state["settings"].get("objective") != "geometry":
            raise ValueError("Resume requires a checkpoint trained with the five-term loss.")
        self.model.load_state_dict(state["model_state_dict"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.epoch, self.best, self.stale = state["epoch"], state["best"], state["stale"]
        torch.set_rng_state(state["cpu_rng"])
        if self.device.type == "cuda" and "cuda_rng" in state:
            torch.cuda.set_rng_state(state["cuda_rng"], self.device)
