"""Fit a 32-token VQ-VAE on a prepared airfoil dataset."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from module.vqvae_trainer import VQVAETrainer
from utils.airfoil import load_split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Prepared .npz file")
    parser.add_argument("--out", type=Path, required=True, help="One directory per run")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, help="Total training epochs (200)")
    parser.add_argument("--batch-size", type=int, help="Contours per batch (128)")
    parser.add_argument("--seed", type=int, help="Training seed (42)")
    parser.add_argument("--stop-after", type=int, help="Pause after this epoch")
    parser.add_argument("--resume", action="store_true", help="Restore the latest training state")
    args = parser.parse_args()
    if args.stop_after is not None and args.stop_after < 1:
        parser.error("The stopping epoch must be positive.")
    torch.set_num_threads(1)
    checkpoint = args.out / "latest.pt"
    log = args.out / "metrics.jsonl"
    defaults = {"epochs": 200, "batch_size": 128, "seed": 42}
    overrides = {k: vars(args)[k] for k in defaults if vars(args)[k] is not None}

    if args.resume:
        if overrides:
            parser.error("Resume uses the saved epoch budget, batch size and seed.")
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        settings = state["settings"]
    else:
        if args.out.exists() and any(args.out.iterdir()):
            parser.error("Use a new output directory or pass --resume.")
        settings = {**defaults, **overrides}
        if min(settings["epochs"], settings["batch_size"]) < 1 or settings["seed"] < 0:
            parser.error("Use positive epochs and batch size and a nonnegative seed.")

    train, validation = load_split(args.data)
    # Identify the ordered training and validation arrays independently of file paths.
    fingerprint = hashlib.sha256(train.numpy())
    fingerprint.update(validation.numpy())
    dataset = {"training": len(train), "validation": len(validation),
               "sha256": fingerprint.hexdigest()}
    if args.resume and settings["dataset"] != dataset:
        parser.error("The contours or split have changed since this run started.")
    settings["dataset"] = dataset
    trainer = VQVAETrainer(train, validation, settings, args.device)
    if args.resume:
        trainer.restore(state)
        lines = log.read_text().splitlines()[:trainer.epoch]
        if len(lines) != trainer.epoch or json.loads(lines[-1])["epoch"] != trainer.epoch:
            parser.error("Metrics and checkpoint epochs do not agree.")
        if args.stop_after is not None and args.stop_after < trainer.epoch:
            parser.error("Cannot resume to an earlier epoch.")
        temporary = log.with_suffix(".tmp")
        temporary.write_text("\n".join(lines) + "\n")
        temporary.replace(log)
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / "settings.json").open("x") as stream:
            json.dump(trainer.settings, stream, indent=2)
            stream.write("\n")

    end = min(args.stop_after or settings["epochs"], settings["epochs"])
    with log.open("a") as stream:
        while trainer.epoch < end and trainer.stale < 30:
            report = trainer.run_epoch(args.out)
            line = json.dumps(report, allow_nan=False)
            print(line, file=stream, flush=True)
            print(line, flush=True)
            trainer.save(checkpoint)


if __name__ == "__main__":
    main()
