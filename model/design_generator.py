"""Autoregressive sampling of a continuous coefficient vector."""

from math import log

import torch
from torch import nn
from torch.distributions import Normal


class PositionalEncoding(nn.Module):
    def __init__(self, length, width):
        super().__init__()
        frequency = torch.exp(torch.arange(0, width, 2).float() * (-log(10000) / width))
        phase = torch.arange(length)[:, None] * frequency
        self.register_buffer("pe", torch.stack([phase.sin(), phase.cos()], -1).flatten(1))

    def forward(self, x):
        return x + self.pe[:x.size(1)]


class TransformerBlock(nn.Module):
    """Pre-normalization, causal attention and a GELU feed-forward layer."""

    def __init__(self, width=128, heads=4, inner=512, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(width, inner), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(inner, width), nn.Dropout(dropout),
        )
        self.ln1 = nn.LayerNorm(width)
        self.ln2 = nn.LayerNorm(width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask):
        h = self.ln1(x)
        attention, _ = self.self_attn(h, h, h, attn_mask=mask)
        x = x + self.dropout(attention)
        return x + self.ffn(self.ln2(x))


def clipped_log_prob(distribution, x):
    """The clipped Gaussian has point masses at both limits and a density inside."""
    mu, sigma = distribution.loc, distribution.scale
    left = torch.special.log_ndtr((-1 - mu) / sigma)
    right = torch.special.log_ndtr((mu - 1) / sigma)
    return torch.where(x <= -1, left, torch.where(x >= 1, right, distribution.log_prob(x)))


class DesignGenerator(nn.Module):
    """Sample L-1 values after a fixed zero that participates in the physical design."""

    def __init__(self, design_dim=32):
        super().__init__()
        self.design_dim = design_dim
        self.input_projection = nn.Linear(1, 128)
        self.pos_encoding = PositionalEncoding(design_dim, 128)
        self.blocks = nn.ModuleList(TransformerBlock() for _ in range(4))
        self.ln_f = nn.LayerNorm(128)
        self.output_mean = nn.Sequential(
            nn.Linear(128, 512), nn.GELU(), nn.Dropout(0.1), nn.Linear(512, 1), nn.Tanh()
        )
        self.output_log_std = nn.Sequential(
            nn.Linear(128, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 1)
        )
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.01 if name.startswith("output_") else 0.02)
                nn.init.zeros_(module.bias)
        nn.init.constant_(self.output_log_std[-1].bias, -1)
        # Dropout must remain disabled for both sides of the importance ratio.
        self.eval()

    def hidden(self, design):
        x = self.pos_encoding(self.input_projection(design.unsqueeze(-1)))
        length = design.size(1)
        mask = x.new_full((length, length), -torch.inf).triu(1)
        for block in self.blocks:
            x = block(x, mask)
        return self.ln_f(x)

    def forward(self, design, temperature=1.0, *, last_only=False):
        if temperature <= 0:
            raise ValueError("Expected a positive temperature.")
        h = self.hidden(design)
        mean = self.output_mean(h).squeeze(-1)
        log_std = self.output_log_std(h).squeeze(-1).clamp(-3, 0)
        if last_only:
            mean, log_std = mean[:, -1], log_std[:, -1]
        return Normal(mean, log_std.exp() * temperature)

    def log_prob(self, design, temperature=1.0):
        distribution = self(design[:, :-1], temperature)
        return clipped_log_prob(distribution, design[:, 1:])

    @torch.no_grad()
    def sample(self, batch_size, temperature=1.0, deterministic=False):
        design = self.input_projection.weight.new_zeros(batch_size, self.design_dim)
        for pos in range(1, self.design_dim):
            current = self(design[:, :pos], temperature, last_only=True)
            design[:, pos] = current.mean if deterministic else current.sample().clamp(-1, 1)
        return design, self.log_prob(design, temperature)
