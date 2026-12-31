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
    add_free = 1.0 - p
    del_free = p * (~protect)
    spread_a = add_free * expand(ratio(avg(a, 4), avg(add_free, 4)), 4)
    spread_d = del_free * expand(ratio(avg(d, 4), avg(del_free, 4)), 4)
    assert not torch.count_nonzero(spread_d * protect).item()
    residual = []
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
        residual.extend(
            ((avg(spread_a, s) - A).abs().amax(), (avg(spread_d, s) - D).abs().amax())
        )
        change = spread_a * expand(ratio(plus + paired, A), s) - spread_d * expand(
            ratio(minus + paired, D), s
        )
        account[s] = (plus - minus, paired, A, D, cap_move, change)
        delta = delta + expand(weights[:, i : i + 1], 32) * change
    err = torch.stack(residual).amax().item()
    assert err < 5.0e-6, err
    return (p + delta).clamp(0.0, 1.0), account
