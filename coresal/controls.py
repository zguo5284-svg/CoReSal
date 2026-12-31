"""Single-process inference interventions on a frozen C model."""

import torch
from . import model as mod
from .update import SCALES
from .spread import joint_update as spread


def install(g, model):
    """Install one ablation before processing a dataset. Other controls use config.GROUP."""
    if g == "I-D":
        mod.joint_update = spread
    if g in ("I-E", "I-G"):
        standard = mod.ControlHead.forward

        def altered(self, *args, **kwargs):
            gates, weights = standard(self, *args, **kwargs)
            if g == "I-E":
                return gates, torch.full_like(weights, 1.0 / 3.0)

            def pool(x, mask):
                den = mask.sum((2, 3), keepdim=True)
                mean = (x * mask).sum((2, 3), keepdim=True) / den.clamp_min(1.0)
                return mean * mask

            for s in SCALES:
                lo, hi, m, p = gates[s]
                vm, vp = self.veto[s]
                gates[s] = (lo, hi, pool(m, vm), pool(p, vp))
            return gates, weights

        mod.ControlHead.forward = altered
    if g == "I-L":
        original_decode = mod.CoReSal.decode

        def only_last(self, *args, **kwargs):
            if kwargs.get("record_direction", False):
                self.tail_index = 0
            r = original_decode(self, *args, **kwargs)
            if kwargs.get("strength", 0) > 0:
                self.tail_index += 1
                assert self.tail_index <= 3 and r["reference"][1] is not None
                if self.tail_index < 3:
                    r["proposed"] = r["corrected"]
                    r["corrected"] = r["p"]
            return r

        mod.CoReSal.decode = only_last

    if g == "I-Q":

        def drop(module, inputs, output):
            return torch.zeros_like(output)

        for head in (model.decoder.read22, model.decoder.read44):
            head.proj.register_forward_hook(drop)
