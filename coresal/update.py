"""Differentiable RCL update. All inputs are network outputs, with no label arguments."""

import torch
import torch.nn.functional as F

SCALES = (4, 16, 32)
LIMIT = 0.25


def avg(x, s):
    return F.avg_pool2d(x, s, s)


def expand(x, s):
    return F.interpolate(x, scale_factor=s, mode="nearest")


def ratio(n, d):
    # With zero capacity the numerator is identically zero.
    return n / torch.where(d > 0, d, torch.ones_like(d))


def joint_update(p, r, regions, weights, protect, limit=LIMIT):
    """Use block means throughout. The n factors in the distribution ratios cancel."""
    a = limit * (1.0 - p) * F.relu(r)
    d = limit * p * F.relu(-r) * (~protect)
    delta = torch.zeros_like(p)
    account = {}
    for i, s in enumerate(SCALES):
        low, high, g, h = regions[s]
        mu, A, D = avg(p, s), avg(a, s), avg(d, s)
        cap_add = torch.minimum(A, F.relu(low - mu))
        cap_del = torch.minimum(D, F.relu(mu - high))
        plus = g * cap_add
        minus = g * cap_del
        cap_move = torch.minimum(A - plus, D - minus).clamp_min(0.0)
        paired = h * cap_move
        change = a * expand(ratio(plus + paired, A), s) - d * expand(
            ratio(minus + paired, D), s
        )
        account[s] = (plus - minus, paired, A, D, cap_move, change)
        delta = delta + expand(weights[:, i : i + 1], 32) * change
    return (p + delta).clamp(0.0, 1.0), account


def evidence(p, r, regions, previous, s):
    qlog, low, high = regions[s]
    q = qlog.sigmoid()
    mu = avg(p, s)
    add = avg(F.relu(r) * (1.0 - p), s)
    remove = avg(F.relu(-r) * p, s)
    diff = (low - mu).relu() - (mu - high).relu()
    if previous is None:
        change = torch.zeros_like(mu)
        support = torch.zeros_like(mu)
        same_mass = same_location = torch.ones_like(mu)
        present = torch.zeros_like(mu)
    else:
        prev, prior_r = previous
        pmu = avg(prev, s)
        pdiff = (low - pmu).relu() - (pmu - high).relu()
        change = mu - pmu
        same_mass = (pdiff * diff >= 0.0).float()
        # Location exchanges require stable evidence for both adding and deleting.
        pos = avg(F.relu(r) * (1.0 - p) * (prior_r > 0.0), s) / (add + 1.0e-7)
        neg = avg(F.relu(-r) * p * (prior_r < 0.0), s) / (remove + 1.0e-7)
        support = torch.minimum(pos, neg)
        same_location = (support >= 0.5).float()
        present = torch.ones_like(mu)
    inputs = torch.cat(
        (q, low, high, high - low, mu, diff, add, remove, change, support, present), 1
    )
    return inputs, same_mass, same_location


def protect_peaks(p, regions):
    with torch.no_grad():
        q, _, _ = regions[4]
        q16, _, _ = regions[16]
        confirmed = (q.sigmoid() >= 0.8) & (expand(q16.sigmoid(), 4) >= 0.6)
        return (
            expand(confirmed.float(), 4).bool()
            & (p >= 0.5)
            & (p == expand(F.max_pool2d(p, 4), 4))
        )
