"""RGB-only PVT-v2-B4-M backbone + IPDiff IRAM + local pyramidal fusion."""

import torch
from torch import nn
import torch.nn.functional as F
from .config import PVT_SHA, digest
from .upstream import Fre_enhance, DropPath

CHANNELS = (64, 128, 320, 512)
DEPTHS = (3, 8, 27, 3)
REDUCTIONS = (8, 4, 2, 1)
WIDTH = 128


def norm(c):
    return nn.LayerNorm(c, eps=1.0e-6)


def tokens(x):
    return x.flatten(2).transpose(1, 2)


def grid(x, h):
    return x.transpose(1, 2).reshape(x.size(0), x.size(2), h, -1)


def resize(x, ref):
    return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)


def conv(a, b, k=3, s=1):
    return nn.Sequential(
        nn.Conv2d(a, b, k, s, k // 2, bias=False), nn.GroupNorm(min(16, b // 4), b), nn.SiLU()
    )


class Stem(nn.Module):
    def __init__(self, a, b, first):
        super().__init__()
        self.proj = nn.Conv2d(a, b, 7, 4, 3) if first else nn.Conv2d(a, b, 3, 2, 1)
        self.norm = norm(b)

    def forward(self, x):
        x = self.proj(x)
        return self.norm(tokens(x)), x.size(2)


class SpatialReductionAttention(nn.Module):
    def __init__(self, c, r):
        super().__init__()
        self.r = r
        self.heads = c // 64
        self.q = nn.Linear(c, c)
        self.kv = nn.Linear(c, c * 2)
        self.proj = nn.Linear(c, c)
        if r > 1:
            self.sr = nn.Conv2d(c, c, r, r)
            self.norm = norm(c)

    def forward(self, x, h):
        b, n, c = x.shape
        q = self.q(x).view(b, n, self.heads, 64).transpose(1, 2)
        if self.r > 1:
            x = self.norm(tokens(self.sr(grid(x, h))))
        k, v = self.kv(x).view(b, -1, 2, self.heads, 64).permute(2, 0, 3, 1, 4).unbind(0)
        z = F.scaled_dot_product_attention(q, k, v)
        return self.proj(z.transpose(1, 2).reshape(b, n, c))


class DW(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.dwconv = nn.Conv2d(c, c, 3, 1, 1, groups=c)

    def forward(self, x, h):
        return tokens(self.dwconv(grid(x, h)))


class MixFFN(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.fc1 = nn.Linear(c, 4 * c)
        self.dwconv = DW(4 * c)
        self.fc2 = nn.Linear(4 * c, c)

    def forward(self, x, h):
        return self.fc2(F.gelu(self.dwconv(self.fc1(x), h)))


class Block(nn.Module):
    def __init__(self, c, r, drop):
        super().__init__()
        self.norm1 = norm(c)
        self.attn = SpatialReductionAttention(c, r)
        self.norm2 = norm(c)
        self.mlp = MixFFN(c)
        self.path = DropPath(drop)

    def forward(self, x, h):
        x = x + self.path(self.attn(self.norm1(x), h))
        return x + self.path(self.mlp(self.norm2(x), h))


class PVT(nn.Module):
    def __init__(self):
        super().__init__()
        a = 3
        pos = 0
        for j, (c, r, d) in enumerate(zip(CHANNELS, REDUCTIONS, DEPTHS), 1):
            setattr(self, "patch_embed%d" % j, Stem(a, c, j == 1))
            setattr(
                self,
                "block%d" % j,
                nn.ModuleList(
                    Block(c, r, 0.1 * (pos + i) / (sum(DEPTHS) - 1)) for i in range(d)
                ),
            )
            setattr(self, "norm%d" % j, norm(c))
            a = c
            pos += d

    def forward(self, x):
        levels = []
        for j in range(1, 5):
            x, h = getattr(self, "patch_embed%d" % j)(x)
            for layer in getattr(self, "block%d" % j):
                x = layer(x, h)
            x = grid(getattr(self, "norm%d" % j)(x), h)
            levels.append(x)
        return levels


def init_pretrained(model, weights):
    if digest(weights) != PVT_SHA:
        raise ValueError("Expected the original PVT-v2-B4-M initialization (see README).")
    state = torch.load(weights, map_location="cpu", weights_only=True)
    assert set(state) - set(model.state_dict()) == {"head.weight", "head.bias"}
    for k in ("head.weight", "head.bias"):
        del state[k]
    model.load_state_dict(state, strict=True)
    print(
        "RGB ImageNet PVT-v2-B4-M: strict", len(state), "tensors, SHA256", PVT_SHA, flush=True
    )


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.rgb = PVT()
        self.lateral = nn.ModuleList(conv(c, WIDTH, 1) for c in CHANNELS)
        self.iram = nn.ModuleList(Fre_enhance(in_channels=WIDTH) for _ in CHANNELS)
        for op in self.iram:
            # This author parameter is converted to an integer for hard FFT indexing.
            op.freq_nums.requires_grad_(False)
        self.fuse = nn.ModuleList(
            nn.Sequential(conv(2 * WIDTH, WIDTH, 1), conv(WIDTH, WIDTH)) for _ in range(3)
        )
        self.detail = nn.Sequential(conv(3, 32, 3, 2), conv(32, 32))

    def forward(self, x):
        src = self.rgb(x)
        levels = []
        for lateral, iram, z in zip(self.lateral, self.iram, src):
            y = lateral(z)
            with torch.autocast("cuda", enabled=False):
                y = iram(y.float())
            levels.append(y)
        for j in (2, 1, 0):
            z = levels[j]
            levels[j] = z + self.fuse[j](torch.cat((z, resize(levels[j + 1], z)), 1))
        return levels, self.detail(x)
