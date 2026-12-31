"""Load only the two pinned IPDiff dependencies from the user's upstream checkout.

The upstream file also imports an unrelated diffusion trainer and optional MMCV
extensions. Select the four IRAM definitions by name after checking its digest.
No downloads or writes take place at model import.
"""

import ast
import hashlib
import os
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

UPSTREAM = Path(
    os.environ.get(
        "CORESAL_IPDIFF_ROOT", Path(__file__).resolve().parents[1] / "external" / "IPDiff"
    )
)
REVISION = "3c711bdf05dbb65db5efee194a28df42e968d61d"


def _verified(name, expected):
    path = UPSTREAM / name
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Check out MathLee/IPDiff at {REVISION} as described in README.md."
        )
    source = path.read_text(encoding="utf-8")
    if hashlib.sha256(source.encode("utf-8")).hexdigest() != expected:
        raise RuntimeError(
            f"Unexpected upstream source at {path}. Use IPDiff commit {REVISION} without edits."
        )
    return source


def _load():
    name = "model/net.py"
    src = _verified(name, "a8d6bc7bb98e9f4bbe90bf9bea36596b0d2df4ebff31cd7798448f16198cd6c5")
    # The original allocates the FFT mask on the default GPU. Using the input's
    # device preserves single-GPU inference and allows a CPU smoke test.
    src = src.replace("torch.zeros(x.shape).cuda()", "torch.zeros(x.shape, device=x.device)")
    tree = ast.parse(src)
    names = {"ChannelAttention", "SpatialAttention", "CASA", "Fre_enhance"}
    tree.body = [
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name in names
    ]
    if len(tree.body) != 4:
        raise RuntimeError("Incomplete IRAM dependency")
    namespace = {"nn": nn, "F": F, "torch": torch, "__name__": "coresal.upstream"}
    exec(compile(tree, str(UPSTREAM / name), "exec"), namespace)
    name = "model/pytorch_ssim/__init__.py"
    ssim = _verified(name, "d21f2fc3b78d564fdc8e1a263e5878f41fb4ea01e92fabaeb0f2dc769538c42a")
    ss_namespace = {"__name__": "coresal.upstream"}
    exec(compile(ssim, str(UPSTREAM / name), "exec"), ss_namespace)
    return namespace["Fre_enhance"], ss_namespace["SSIM"]


Fre_enhance, SSIM = _load()

try:
    from timm.models.layers import DropPath
except ImportError:
    # For inference, stochastic depth is the identity. Training intentionally
    # requires timm, so an absent dependency cannot change the training RNG.
    class DropPath(nn.Module):
        def __init__(self, drop_prob):
            super().__init__()
            self.drop_prob = drop_prob

        def forward(self, x):
            if self.training:
                raise RuntimeError("Training requires timm. See requirements.txt.")
            return x
