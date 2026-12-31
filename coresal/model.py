"""RCL-Diff. Encode RGB once and query shared clean-mask and correction heads."""

from .config import GROUP
import math
import torch
import torch.nn.functional as F
from torch import nn
from .encoder import Encoder, conv, tokens, grid, resize, WIDTH
from .update import SCALES, joint_update, evidence, protect_peaks, avg

C = WIDTH
LEVEL = {4: 0, 16: 2, 32: 3}


def mixed():
    return torch.autocast(
        device_type="cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()
    )


class RegionHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.region = nn.ModuleList(
            nn.Sequential(conv(C, 64), nn.Conv2d(64, 3, 1)) for _ in SCALES
        )
        for h in self.region:
            with torch.no_grad():
                h[-1].bias.copy_(torch.tensor([-1.0, -3.5, -2.0]))
        self.scene = nn.Sequential(nn.Linear(2 * C, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, levels):
        out = {}
        for head, s in zip(self.region, SCALES):
            logits = head(levels[LEVEL[s]]).float()
            q, lower, gap = logits.chunk(3, 1)
            low = lower.sigmoid()
            high = low + (1.0 - low) * gap.sigmoid()
            if GROUP == "T1":
                center = (low + high) * 0.5
                low = high = center
            out[s] = (q, low, high)
        z = levels[-1]
        scene = self.scene(torch.cat((z.mean((2, 3)), z.amax((2, 3))), 1)).float()
        return out, scene


class TimeEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer(
            "freq", torch.exp(torch.linspace(math.log(0.04), math.log(6.0), C // 2))
        )
        self.map = nn.Sequential(nn.Linear(C, 2 * C), nn.SiLU(), nn.Linear(2 * C, C))

    def forward(self, logsnr):
        t = logsnr.float().reshape(-1, 1) * self.freq[None]
        return self.map(torch.cat((t.sin(), t.cos()), 1))


class ReadImage(nn.Module):
    """Time-modulated mask queries, co-located image evidence and global RGB keys."""

    def __init__(self, stride):
        super().__init__()
        self.stride = stride
        self.film = nn.Linear(C, C * 2)
        self.query = conv(2 * C, C, 1)
        self.norm_q = nn.LayerNorm(C)
        self.norm_kv = nn.LayerNorm(C)
        self.q = nn.Linear(C, C)
        self.kv = nn.Linear(C, 2 * C)
        self.proj = nn.Linear(C, C)
        self.local = nn.Sequential(conv(C, C), conv(C, C, 1))

    def forward(self, z, img, t):
        b, c, h, w = z.shape
        scale, bias = self.film(t).chunk(2, 1)
        z = (
            self.query(torch.cat((z, img), 1)) * (1.0 + scale[:, :, None, None])
            + bias[:, :, None, None]
        )
        kv = avg(img, self.stride) if self.stride > 1 else img
        q = self.q(self.norm_q(tokens(z))).view(b, h * w, 4, C // 4).transpose(1, 2)
        k, v = (
            self.kv(self.norm_kv(tokens(kv)))
            .view(b, -1, 2, 4, C // 4)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        mix = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, h * w, c)
        z = z + grid(self.proj(mix), h)
        return z + self.local(z)


class MaskDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.time = TimeEmbedding()
        self.noise = nn.Sequential(nn.PixelUnshuffle(4), conv(16, 64, 3))
        self.down44 = conv(64, C, 3, 2)
        self.down22 = conv(C, C, 3, 2)
        self.read22 = ReadImage(1)
        self.read44 = ReadImage(2)
        self.up44 = conv(2 * C, C, 1)
        self.up88 = nn.Sequential(conv(2 * C + 64, C, 1), conv(C, 96))
        self.detail = nn.Sequential(conv(96, 128, 3), nn.PixelShuffle(2))
        self.refine = nn.Sequential(conv(32 + 32, 48), conv(48, 32))
        self.predict = nn.Sequential(nn.Conv2d(32, 4, 3, padding=1), nn.PixelShuffle(2))
        nn.init.constant_(self.predict[0].bias, -2.0)

    def forward(self, xt, logsnr, levels, detail):
        t = self.time(logsnr)
        z88 = self.noise(xt)
        z44 = self.down44(z88)
        a = self.read22(self.down22(z44), levels[2], t)
        b = self.read44(self.up44(torch.cat((resize(a, z44), z44), 1)), levels[1], t)
        c = self.up88(torch.cat((resize(b, z88), levels[0], z88), 1))
        detail_out = self.refine(torch.cat((self.detail(c), detail), 1))
        logits = self.predict(detail_out).float()
        return logits, detail_out, c, t


class DirectionHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.rgb = conv(C, 64, 1)
        self.dir = nn.Sequential(
            conv(16 + 32 + 32 + 4, 48),
            conv(48, 32),
            nn.Conv2d(32, 4, 3, padding=1),
            nn.PixelShuffle(2),
        )

    def forward(self, feat, detail, decoded, p):
        z = F.pixel_shuffle(self.rgb(feat), 2)
        x = torch.cat((z, detail, decoded, F.pixel_unshuffle(p, 2)), 1)
        raw = self.dir(x).float()
        return raw, raw.tanh()


class ControlHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.time = nn.Linear(C, 16)
        self.context = conv(96, 32, 1)
        self.rgb = nn.ModuleList(conv(C, 32, 1) for _ in SCALES)
        self.gates = nn.ModuleList(
            nn.Sequential(
                conv(32 + 32 + 11 + 16, 48, 1),
                conv(48, 32),
                nn.Conv2d(32, 5 if s == 32 else 2, 1),
            )
            for s in SCALES
        )
        for head in self.gates:
            with torch.no_grad():
                head[-1].bias[:2].fill_(-0.7)

    def forward(self, p, r, levels, regions, dec, t, previous, strength):
        with mixed():
            time = self.time(t).float()[:, :, None, None]
            state = self.context(dec).float()
        gates = {}
        if not self.training:
            self.veto = {}
            self.iv_reference = {}
        for s, img, gate in zip(SCALES, self.rgb, self.gates):
            inp, ok_mass, ok_place = evidence(p, r, regions, previous, s)
            n = inp.size(2)
            pooled = state if s == 4 else avg(state, s // 4)
            with mixed():
                z = img(levels[LEVEL[s]])
                raw = gate(torch.cat((z, pooled, inp, time.expand(-1, -1, n, n)), 1)).float()
            g, h = raw[:, :2].sigmoid().chunk(2, 1)
            if not self.training:
                self.veto[s] = (ok_mass, ok_place)
            if GROUP == "IV":
                ok_mass = torch.ones_like(ok_mass)
                ok_place = torch.ones_like(ok_place)
                if not self.training:
                    self.iv_reference[s] = (strength * g, strength * h, ok_mass, ok_place)
            if GROUP in ("I00", "I01"):
                g = torch.zeros_like(g)
            if GROUP in ("I00", "I10"):
                h = torch.zeros_like(h)
            gates[s] = (*regions[s][1:], strength * g * ok_mass, strength * h * ok_place)
            if s == 32:
                weights = raw[:, 2:].softmax(1)
        if GROUP == "I16":
            weights = torch.zeros_like(weights)
            weights[:, 1] = 1.0
        return gates, weights


def subset(pack, indices):
    levels, detail, regions, scene = pack
    return (
        [z[indices] for z in levels],
        detail[indices],
        {s: tuple(z[indices] for z in v) for s, v in regions.items()},
        scene[indices],
    )


class CoReSal(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.regions = RegionHead()
        self.decoder = MaskDecoder()
        self.direction = DirectionHead()
        self.control = ControlHead()
        # Preserve shared-layer initialization and the random generator state.
        if GROUP == "T0":
            del self.regions, self.direction, self.control

    def encode(self, x):
        with mixed():
            levels, detail = self.encoder(x)
            if GROUP == "T0":
                regions, scene = {}, x.new_zeros(len(x), 1)
            else:
                regions, scene = self.regions(levels)
        return levels, detail, regions, scene

    def decode(self, pack, xt, logsnr, *, strength=0.0, previous=None, record_direction=False):
        levels, detail, regions, scene = pack
        with mixed():
            logits, dense, local, t = self.decoder(xt, logsnr, levels, detail)
        p = logits.sigmoid()
        out = dict(logits=logits, p=p, corrected=p)
        if GROUP == "T0":
            if strength > 0.0 or record_direction:
                out["reference"] = (p.detach(), None)
            return out
        if strength > 0.0 or record_direction:
            with mixed():
                raw, r = self.direction(levels[0], detail, dense, p.detach())
            out.update(raw=raw, r=r, reference=(p.detach(), r.detach()))
        if strength > 0.0:
            gates, weights = self.control(p, r, levels, regions, local, t, previous, strength)
            keep = protect_peaks(p, regions)
            if not self.training:
                out.update(
                    would_protect=keep,
                    veto=self.control.veto,
                    iv_reference=self.control.iv_reference,
                )
            if GROUP == "IP":
                keep = torch.zeros_like(keep)
            if not self.training:
                out["protected"] = keep
            changed, account = joint_update(p, r, gates, weights, keep)
            out.update(corrected=changed, account=account, weights=weights, gates=gates)
        return out
