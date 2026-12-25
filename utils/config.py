"""Training settings for the three field experiments."""

from dataclasses import dataclass

from env import ENVIRONMENTS


@dataclass(frozen=True)
class Settings:
    task: str
    seed: int = 42
    epochs: int = 1000
    steps: int = 30
    batch: int = 64
    candidates: int = 256
    warmup: int = 100
    minibatch: int = 32

    @classmethod
    def from_saved(cls, *, selection="topk", **settings):
        """Only resume runs that use Top-K after warm-up."""
        if selection != "topk":
            raise ValueError("Resuming requires a Top-K training run.")
        return cls(**settings)

    def __post_init__(self):
        if self.task not in ENVIRONMENTS:
            raise ValueError(f"Unknown task {self.task}.")
        if self.batch < 2 or self.candidates < self.batch:
            raise ValueError("Require 2 <= batch <= candidates.")
        if self.minibatch < 2:
            raise ValueError("Pairwise ranking requires a minibatch size of at least two.")
        if min(self.steps, self.epochs) < 1 or min(self.warmup, self.seed) < 0:
            raise ValueError("Check seed, horizon, epoch count and warm-up.")
