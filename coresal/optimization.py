"""Per-batch schedule, loss and optimizer update."""

import math
import torch
from .objective import objective

BASE_LR = 1.0e-4
MIN_LR = 1.0e-6
DECAY = 0.01


def learning_rate(step, total):
    return MIN_LR + 0.5 * (BASE_LR - MIN_LR) * (1.0 + math.cos(math.pi * step / (total - 1)))


def train_step(model, opt, data, ids, epoch, batch, step, total, weight):
    lr = learning_rate(step, total)
    for group in opt.param_groups:
        group["lr"] = lr
    opt.zero_grad(set_to_none=True)
    x, y = data.get(ids)
    loss, stats = objective(model, x, y, epoch, batch, ids, trajectory_weight=weight)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), max_norm=1.0, error_if_nonfinite=True
    )
    values = stats.cpu().tolist()
    if not all(math.isfinite(z) for z in values):
        raise FloatingPointError("Non-finite training loss at step " + str(step + 1))
    opt.step()
    return values, norm.item(), lr
