"""CoReSal training losses. Ground truth enters supervised losses and the forward q sample only."""

from .config import GROUP
import torch
import torch.nn.functional as F
from .model import subset
from .update import avg, SCALES, LIMIT
from .diffusion import forward_noise, trajectory
from .upstream import SSIM

ssim = SSIM(window_size=11, size_average=True)
bce = F.binary_cross_entropy_with_logits


def edge(z):
    return (z - F.avg_pool2d(z, 3, 1, 1)).abs()


class MaskLoss:
    """Weighted pixel BCE/IoU, local edge and real/imaginary frequency SSIM."""

    def __init__(self, y):
        self.y = y
        blur = F.avg_pool2d(F.avg_pool2d(y, (1, 31), 1, (0, 15)), (31, 1), 1, (15, 0))
        self.weight = 1.0 + 5.0 * (y - blur).abs()
        self.edge = edge(y)
        self.fft = torch.fft.fft2(y, norm="forward")

    def __call__(self, p, logits=None):
        w = self.weight
        y = self.y
        if logits is None:
            logits = torch.logit(p, eps=1.0e-6)
        wbce = (w * bce(logits, y, reduction="none")).sum((2, 3)) / w.sum((2, 3))
        match = (w * p * y).sum((2, 3))
        union = (w * (p + y)).sum((2, 3)) - match
        iou = 1.0 - (match + 1.0) / (union + 1.0)
        boundary = F.binary_cross_entropy(edge(p).clamp(1.0e-6, 1.0 - 1.0e-6), self.edge)
        f = torch.fft.fft2(p, norm="forward")
        freq = 1.0 - 0.5 * (ssim(f.real, self.fft.real) + ssim(f.imag, self.fft.imag))
        return (wbce + iou).mean() + boundary + freq


def pinball(target, estimate, q):
    diff = target - estimate
    return torch.maximum(q * diff, (q - 1.0) * diff).mean()


def region_loss(pack, y):
    regions, scene = pack[2:]
    present = (y.amax((2, 3)) > 0.0).float()
    scene_loss = bce(scene, present)
    total = 0.0
    for s in SCALES:
        q, lower, upper = regions[s]
        truth = avg(y, s)
        local = (truth > 0.0).float()
        total = (
            total
            + bce(q, local)
            + 4.0 * (pinball(truth, lower, 0.10) + pinball(truth, upper, 0.90))
        )
    return total / 3.0 + 0.15 * scene_loss


def error_loss(out, y):
    p = out["p"].detach()
    raw, r = out["raw"], out["r"]
    u, v = (y - p).relu(), (p - y).relu()
    # Normalize the two directions separately, with a floor for nearly empty targets.
    positive = (u * F.softplus(-2.0 * raw)).mean() / u.mean().clamp_min(0.005)
    negative = (v * F.softplus(2.0 * raw)).mean() / v.mean().clamp_min(0.005)
    direction = 0.5 * (positive + negative)
    pred_a = LIMIT * (1.0 - p) * r.relu()
    pred_d = LIMIT * p * (-r).relu()
    pixel = (pred_a - torch.minimum(u, LIMIT * (1.0 - p))).abs().mean()
    pixel = pixel + (pred_d - torch.minimum(v, LIMIT * p)).abs().mean()
    control = 0.0
    for s in SCALES:
        net, move, add_cap, del_cap, move_cap, _ = out["account"][s]
        with torch.no_grad():
            a, d = avg(u, s), avg(v, s)
            required = (a - d).clamp(min=-del_cap, max=add_cap)
            paired = torch.minimum(torch.minimum(a, d), move_cap)
        control = control + (net - required).abs().mean() + (move - paired).abs().mean()
    return direction + 4.0 * pixel + 8.0 * control / 3.0


def stage(epoch):
    if not (1 <= epoch <= 150):
        raise ValueError(epoch)
    return 1 if epoch <= 30 else 2 if epoch <= 100 else 3


def distinct_samples(ids):
    chosen = []
    seen = set()
    for i, value in enumerate(ids.tolist()):
        if value // 8 not in seen:
            chosen.append(i)
            seen.add(value // 8)
        if len(chosen) == 4:
            break
    if len(chosen) < 4:
        # Only relevant when a small training batch contains many rotated views.
        chosen.extend(i for i in range(len(ids)) if i not in chosen)
    return chosen[:4]


def objective(model, x, y, epoch, batch_number, ids, *, trajectory_weight):
    phase = stage(epoch)
    strength = min(1.0, max(0.0, (epoch - 30) / 20.0))
    xt, logsnr = forward_noise(y)
    pack = model.encode(x)
    out = model.decode(pack, xt, logsnr, strength=strength)
    region = out["p"].new_zeros(()) if GROUP == "T0" else region_loss(pack, y)
    mask = MaskLoss(y)
    base = mask(out["p"], out["logits"])
    joint = base
    correction = base.new_zeros(())
    extra = base.new_zeros(())
    if phase >= 2 and GROUP != "T0":
        updated = mask(out["corrected"])
        if GROUP != "T2":
            correction = error_loss(out, y)
        joint = 0.35 * base + 0.65 * updated
    if phase == 3 and batch_number % 4 == 0 and GROUP == "T3":
        # Match the initial noise plus 9 stochastic posterior draws of the skipped branch.
        with torch.no_grad():
            noise = torch.randn(4, 1, *y.shape[-2:], device=y.device)
            for _ in range(9):
                noise = torch.randn_like(noise)
    elif phase == 3 and batch_number % 4 == 0:
        indices = distinct_samples(ids)
        short = subset(pack, indices)
        labels = y[indices]
        short_mask = MaskLoss(labels)
        steps = trajectory(model, short)
        for w, out_i in zip((0.2, 0.3, 0.5), steps):
            if GROUP == "T0":
                extra = extra + w * short_mask(out_i["p"], out_i["logits"])
            elif GROUP == "T2":
                extra = extra + w * (
                    0.80 * short_mask(out_i["corrected"])
                    + 0.20 * short_mask(out_i["p"], out_i["logits"])
                )
            else:
                extra = extra + w * (
                    0.80 * short_mask(out_i["corrected"])
                    + 0.20 * short_mask(out_i["p"], out_i["logits"])
                    + 0.12 * error_loss(out_i, labels)
                )
    total = joint + 0.30 * region + 0.12 * correction + trajectory_weight * extra
    stats = torch.stack(
        (total.detach(), base.detach(), region.detach(), correction.detach(), extra.detach())
    )
    return total, stats
