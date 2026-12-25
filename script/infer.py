"""Sample one design and run its feedback controller on the CPU."""

import argparse
import json
from pathlib import Path

import torch

from env import make
from model.joint import Networks


@torch.inference_mode()
def rollout(checkpoint, seed):
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = data["settings"]
    nets = Networks(cfg["task"])
    nets.load_state_dict(data["networks"])
    nets.eval()

    torch.manual_seed(seed)
    design, _ = nets.designer.sample(1)
    actions = []
    with make(cfg["task"], steps=cfg["steps"]) as env:
        obs, _ = env.reset(seed=seed, options={"design": design[0].numpy()})
        for _ in range(cfg["steps"]):
            state = torch.from_numpy(obs).unsqueeze(0)
            action, _ = nets.actor(state, design, deterministic=True)
            obs, _, done, truncated, info = env.step(action[0].numpy())
            actions.append(action.item())
            if done or truncated:
                break

    return {
        "task": cfg["task"],
        "design": design[0].tolist(),
        "actions": actions,
        "return": info["design_reward"],
        "truncated": truncated,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(rollout(args.checkpoint, args.seed), allow_nan=False))


if __name__ == "__main__":
    main()
