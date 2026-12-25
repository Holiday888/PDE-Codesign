"""Train a joint design and control model or resume a checkpoint."""

import argparse
from dataclasses import asdict, fields
import json
from pathlib import Path

import torch

from env import ENVIRONMENTS
from module.trainer import Trainer
from utils.config import Settings


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=ENVIRONMENTS)
    parser.add_argument("--out", type=Path, required=True, help="One directory per run")
    parser.add_argument("--device", default="cpu", help="cpu, cuda, or a CUDA device such as cuda:1")
    parser.add_argument("--workers", type=int, default=1, help="CPU simulation threads")
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--resume", action="store_true", help="Restore settings and state from --out")
    parser.add_argument("--stop-after", type=int, help="Stop at this epoch without changing the schedule")

    # Keep training defaults in Settings so the Python API and CLI cannot drift.
    group = parser.add_argument_group("new runs only")
    group.add_argument("--seed", type=int, help="Training seed (42)")
    group.add_argument("--epochs", type=int, help="Total training epochs (1000)")
    group.add_argument("--steps", type=int, help="Control actions per episode (30)")
    group.add_argument("--warmup", type=int, help="Epochs with random candidate selection (100)")
    group.add_argument("--batch", type=int, help="Designs simulated per epoch (64)")
    group.add_argument("--candidates", type=int, help=f"Candidate pool size ({Settings.candidates})")
    group.add_argument("--minibatch", type=int, help="Designs per optimization minibatch (32)")
    args = parser.parse_args()
    if min(args.workers, args.save_every) < 1 or (args.stop_after is not None and args.stop_after < 1):
        parser.error("Workers, checkpoint interval and stopping epoch must be positive.")
    overrides = {f.name: getattr(args, f.name) for f in fields(Settings)
                 if f.name != "task" and getattr(args, f.name) is not None}
    if args.resume and overrides:
        parser.error("Resume uses the saved settings. Remove the new-run options.")
    return args, overrides


def main():
    args, overrides = parse_args()
    torch.set_num_threads(1)
    checkpoint = args.out / "latest.pt"
    log = args.out / "metrics.jsonl"
    settings = args.out / "settings.json"
    if args.resume:
        trainer = Trainer.resume(checkpoint, device=args.device, workers=args.workers)
        if trainer.cfg.task != args.task:
            raise ValueError("The checkpoint belongs to a different task.")
        if Settings.from_saved(**json.loads(settings.read_text())) != trainer.cfg:
            raise ValueError("Saved settings and checkpoint do not agree.")
        # A crash can leave metrics ahead of the last completed checkpoint.
        lines = log.read_text().splitlines()[:trainer.epoch]
        if len(lines) != trainer.epoch or json.loads(lines[-1])["epoch"] != trainer.epoch:
            raise ValueError("Metrics and checkpoint epochs do not agree.")
        if args.stop_after is not None and args.stop_after < trainer.epoch:
            raise ValueError("Cannot resume to an epoch earlier than the checkpoint.")
        if trainer.epoch >= (args.stop_after or trainer.cfg.epochs):
            return
        temporary = log.with_suffix(".tmp")
        temporary.write_text("\n".join(lines) + "\n")
        temporary.replace(log)
    else:
        if args.out.exists() and any(args.out.iterdir()):
            raise FileExistsError("Use an empty output directory or pass --resume.")
        cfg = Settings(task=args.task, **overrides)
        trainer = Trainer(cfg, device=args.device, workers=args.workers)
        args.out.mkdir(parents=True, exist_ok=True)
        with settings.open("x") as stream:
            json.dump(asdict(cfg), stream, indent=2)
            stream.write("\n")

    end = min(args.stop_after or trainer.cfg.epochs, trainer.cfg.epochs)
    with log.open("a") as stream:
        while trainer.epoch < end:
            line = json.dumps(trainer.run_epoch(args.out), allow_nan=False)
            print(line, flush=True)
            print(line, file=stream, flush=True)
            if trainer.epoch % args.save_every == 0 or trainer.epoch == end:
                trainer.save(checkpoint)


if __name__ == "__main__":
    main()
