"""Prepare airfoil training arrays or reconstruct one contour using its own scale."""

import argparse
from pathlib import Path

import numpy as np
import torch

from model.vqvae import VQVAE
from utils.airfoil import prepare, read_contour, restore_contour


def load_tokenizer(path):
    """Load the tokenizer from a training checkpoint."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = VQVAE()
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.eval()


@torch.inference_mode()
def reconstruct(path, checkpoint, output):
    vector, origin, span = read_contour(path)
    model = load_tokenizer(checkpoint)
    tokens = model.encode(torch.from_numpy(vector)[None])
    decoded = model.decode_tokens(tokens)[0].numpy()
    points = restore_contour(decoded, origin, span)
    if not np.isfinite(points).all():
        raise FloatingPointError("Non-finite reconstructed coordinates.")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use an empty reconstruction directory.")
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "tokens.npy", tokens[0].numpy())
    np.savetxt(output / "reconstructed.dat", points, fmt="%.12g")
    print(f"Normalized reconstruction MSE = {np.mean((decoded - vector)**2):.8g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("prepare", help="Read a folder of ordered .dat files")
    build.add_argument("--data", type=Path, required=True)
    build.add_argument("--out", type=Path, required=True, help="New .npz file")
    build.add_argument("--seed", type=int, default=42)
    build.add_argument("--workers", type=int, default=1, help="Parallel contour readers")
    build.add_argument("--limit", type=int, help="Use the first N sorted filenames")
    decode = commands.add_parser("reconstruct", help="Encode and decode one .dat file")
    decode.add_argument("--input", type=Path, required=True)
    decode.add_argument("--checkpoint", type=Path, required=True)
    decode.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == "prepare":
        train, val = prepare(args.data, args.out, seed=args.seed, limit=args.limit,
                             workers=args.workers)
        print(f"Training contours = {train}, validation contours = {val}")
    else:
        reconstruct(args.input, args.checkpoint, args.out)


if __name__ == "__main__":
    main()
