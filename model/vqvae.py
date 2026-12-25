"""Vector-quantized autoencoder for ordered airfoil contours."""

from collections import OrderedDict
import math

import torch
from torch import nn
from torch.nn import functional as F

from utils.airfoil import POINTS


CODES, LENGTH, WIDTH = 256, 32, 16
VOCAB = CODES + 3  # Reserve three entries for sequence markers in existing checkpoints.


def _mlp(inputs, hidden, outputs):
    layers = []
    for width in hidden:
        layers.extend([nn.Linear(inputs, width), nn.LayerNorm(width), nn.ReLU(), nn.Dropout(0.1)])
        inputs = width
    layers.append(nn.Linear(inputs, outputs))
    for layer in layers:
        if isinstance(layer, nn.Linear):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
    return nn.Sequential(*layers)


class Quantizer(nn.Module):
    """Use only content entries for nearest-neighbor assignment and EMA updates."""

    def __init__(self):
        super().__init__()
        self.register_buffer("codebook", torch.zeros(VOCAB, WIDTH))
        self.register_buffer("ema_sum", torch.zeros(CODES, WIDTH))
        self.register_buffer("ema_count", torch.zeros(CODES))

    @staticmethod
    def distances(z, table):
        return z.square().sum(-1, keepdim=True) - 2 * (z @ table.T) + table.square().sum(-1)

    @staticmethod
    def _candidates(z):
        if len(z) < CODES:
            z = z.repeat(math.ceil(CODES / len(z)), 1)
            z = z + torch.randn_like(z) * (0.01 / math.sqrt(WIDTH))
        return z[:CODES]

    @torch.no_grad()
    def _initialize(self, z):
        self.codebook[:CODES].copy_(self._candidates(z))
        for entry in self.codebook[CODES:]:
            entry.normal_(std=0.01 / math.sqrt(WIDTH))
        self.ema_sum.copy_(self.codebook[:CODES])
        self.ema_count.fill_(1)

    @torch.no_grad()
    def _update(self, z, assignments, count):
        # Update per-code sums and counts with exponential moving averages.
        self.ema_sum.mul_(0.99).add_(0.01 * (assignments @ z))
        self.ema_count.mul_(0.99).add_(0.01 * count)
        usage = self.ema_count[:, None]
        centers = self.ema_sum / usage.clamp_min(1)
        self.codebook[:CODES].copy_(torch.where(usage >= 1, centers, self._candidates(z)))

    def forward(self, latent):
        z = latent.flatten(0, 1)
        if self.training and not self.ema_count.any():
            self._initialize(z)
        # Use a snapshot because EMA changes the table before backward.
        table = self.codebook[:CODES].clone()
        d = self.distances(z, table)
        ids = d.argmin(-1)
        q = F.embedding(ids, table)
        assignments = z.new_zeros(CODES, len(ids)).scatter_(0, ids[None], 1)
        counts = assignments.sum(-1)
        usage = counts / len(ids)
        if self.training:
            self._update(z, assignments, counts)
            # Use hard frequencies in the forward pass and backpropagate through the mean softmax.
            soft = (-d).softmax(dim=-1).mean(dim=0)
            usage = usage + (soft - soft.detach())
        entropy = -(usage * (usage + 1e-8).log()).sum()
        metrics = {
            "commit": F.mse_loss(z, q),
            "entropy_gap": math.log(CODES) - entropy,
            "perplexity": (-(usage * (usage + 1e-7).log()).sum()).exp(),
        }
        return (z + (q - z).detach()).view_as(latent), metrics


class VQVAE(nn.Module):
    """Convert a normalized [B,514] contour into 32 codes of width 16."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(OrderedDict(
            encoder=_mlp(2 * POINTS, (514, 512, 256), LENGTH * WIDTH),
        ))
        self.decoder = nn.Sequential(OrderedDict(
            decoder=_mlp(LENGTH * WIDTH, (256, 512, 514), 2 * POINTS),
        ))
        self.quantizer = Quantizer()

    def encode(self, x):
        latent = self.encoder(x).reshape(-1, LENGTH, WIDTH)
        return self.quantizer.distances(latent, self.quantizer.codebook[:CODES]).argmin(-1)

    def get_token_embeddings(self, tokens):
        return F.embedding(tokens, self.quantizer.codebook)

    def decode_tokens(self, tokens):
        if tokens.ndim != 2 or tokens.size(1) != LENGTH:
            raise ValueError("Each geometry must contain exactly 32 tokens.")
        if tokens.dtype not in (torch.int32, torch.int64) or ((tokens < 0) | (tokens >= CODES)).any():
            raise ValueError("Geometry tokens must be integers from 0 through 255.")
        return self.decoder(self.get_token_embeddings(tokens).flatten(1))

    def forward(self, x):
        latent = self.encoder(x).reshape(-1, LENGTH, WIDTH)
        q, metrics = self.quantizer(latent)
        reconstruction = self.decoder(q.flatten(1))
        # Validation keeps all five terms and uses MSE for reconstruction.
        criterion = F.l1_loss if self.training else F.mse_loss
        metrics["recon"] = criterion(reconstruction, x)
        # Separate x and y before taking second differences along each contour.
        xy = reconstruction.reshape(-1, 2, POINTS)
        metrics["smoothness"] = xy.diff(n=2, dim=-1).square().sum(1).mean()
        metrics["closure"] = (xy[:, :, 0] - xy[:, :, -1]).square().sum(1).mean()
        vq = metrics["commit"] + metrics["entropy_gap"]
        loss = 2 * metrics["recon"] + vq + metrics["smoothness"] + metrics["closure"]
        return {"loss": loss, **metrics}
