"""Conditional continuous diffusion. Labels only occur in the forward-noise function."""

import math
import torch
from .config import SIDE

A = math.atan(math.exp(-7.5))
B = math.atan(math.exp(7.5))
SHIFT = 2.0 * math.log(64.0 / SIDE)
N_STEPS = 10
TAIL = 3


def schedule(t):
    return -2.0 * torch.log(torch.tan(A + t * (B - A))) + SHIFT


def forward_noise(y):
    t = torch.rand(len(y), device=y.device)
    logsnr = schedule(t)
    f = logsnr.view(-1, 1, 1, 1)
    return f.sigmoid().sqrt() * (2.0 * y - 1.0) + (-f).sigmoid().sqrt() * torch.randn_like(
        y
    ), logsnr


def posterior(xt, clean, level, next_level, last):
    c = -torch.expm1(level - next_level)
    coef = (1.0 - c) / level.sigmoid().sqrt()
    mu = next_level.sigmoid().sqrt() * (coef * xt + c * (2.0 * clean - 1.0))
    if last:
        return mu
    return mu + (-next_level).sigmoid().mul(c).sqrt() * torch.randn_like(xt)


def trajectory(model, pack, steps=N_STEPS):
    """Ten shared decoder calls by default. Only the last three are differentiated in training."""
    if steps <= TAIL:
        raise ValueError("The sampler needs at least one step before the correction tail.")
    b = len(pack[1])
    device = pack[1].device
    xt = torch.randn(b, 1, SIDE, SIDE, device=device)
    levels = schedule(torch.linspace(1.0, 0.0, steps + 1, device=device))
    first = steps - TAIL
    with torch.no_grad():
        for i in range(first):
            out = model.decode(pack, xt, levels[i].expand(b), record_direction=(i == first - 1))
            xt = posterior(xt, out["p"], levels[i], levels[i + 1], False)
        reference = out["reference"]
    tail = []
    for i in range(first, steps):
        out = model.decode(pack, xt, levels[i].expand(b), strength=1.0, previous=reference)
        reference = out["reference"]
        xt = posterior(xt, out["corrected"], levels[i], levels[i + 1], i == steps - 1)
        tail.append(out)
    return tail
