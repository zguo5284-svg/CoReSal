"""Full official training splits and the eight offline views used by CoReSal."""

import hashlib
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from .config import BATCH, SIDE, TRAIN


def _encode(image, fmt):
    buf = io.BytesIO()
    opts = {"quality": 75} if fmt == "JPEG" else {}
    image.save(buf, format=fmt, **opts)
    return buf.getvalue()


def views(rgb_file, gt_file):
    """Keep the original bitstream, then create three rotations and four mirrored views."""
    color = rgb_file.read_bytes()
    truth = gt_file.read_bytes()
    yield color, truth
    with Image.open(io.BytesIO(color)) as x, Image.open(io.BytesIO(truth)) as g:
        if x.size != g.size:
            raise ValueError(f"Training pair differs in size: {rgb_file.name}")
        x = x.convert("RGB")
        t = Image.Transpose
        for mirror in (False, True):
            a, b = (
                (x.transpose(t.FLIP_LEFT_RIGHT), g.transpose(t.FLIP_LEFT_RIGHT))
                if mirror
                else (x, g)
            )
            for turn in (None, t.ROTATE_90, t.ROTATE_180, t.ROTATE_270):
                if turn is None and not mirror:
                    continue
                rgb, gt = (a, b) if turn is None else (a.transpose(turn), b.transpose(turn))
                yield _encode(rgb, "JPEG"), _encode(gt, "PNG")


def pair_files(root, ds):
    def collect(dir, formats):
        files = [p for p in dir.iterdir() if p.is_file() and p.suffix.lower() in formats]
        index = {p.stem: p for p in files}
        if len(index) != len(files):
            raise ValueError(f"Duplicate image stem in {dir}")
        return index

    rgb = collect(root / "Imgs", {".jpg", ".jpeg", ".png"})
    masks = collect(root / "GT", {".png"})
    if set(rgb) != set(masks) or len(rgb) != TRAIN[ds]:
        raise ValueError(f"Expected {TRAIN[ds]} paired training image stems in {root}")
    return [(rgb[k], masks[k]) for k in sorted(rgb)]


def preprocess(pair):
    rgb, gt = pair
    im = cv2.imdecode(
        np.frombuffer(rgb, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    )
    y = cv2.imdecode(
        np.frombuffer(gt, np.uint8), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION
    )
    if im is None or y is None or im.shape[:2] != y.shape:
        raise ValueError("Invalid image or mask")
    interp = cv2.INTER_AREA if min(y.shape) > SIDE else cv2.INTER_LINEAR
    result = np.empty((SIDE, SIDE, 4), np.uint8)
    result[:, :, :3] = cv2.resize(im, (SIDE, SIDE), interpolation=interp)[:, :, ::-1]
    result[:, :, 3] = cv2.resize(
        (y > 128).astype("uint8") * 255, (SIDE, SIDE), interpolation=interp
    )
    return result


class Images:
    """Cache eight resized RGB/mask views per source image in host memory."""

    def __init__(self, path, dataset, seed):
        self.seed = seed
        files = pair_files(Path(path), dataset)
        self.n = len(files) * 8
        self.cache = torch.empty((self.n, SIDE, SIDE, 4), dtype=torch.uint8)
        dest = self.cache.numpy()
        cv2.setNumThreads(1)

        def load(i):
            rgb, gt = files[i]
            h = hashlib.sha256(rgb.stem.encode("utf-8"))
            for j, pair in enumerate(views(rgb, gt)):
                view = preprocess(pair)
                h.update(view.tobytes())
                dest[8 * i + j] = view
            return h.digest()

        with ThreadPoolExecutor(max_workers=6) as pool:
            checksum = hashlib.sha256()
            for fingerprint in pool.map(load, range(len(files))):
                checksum.update(fingerprint)
        self.digest = checksum.hexdigest()
        self.avg = torch.tensor([0.485, 0.456, 0.406], device="cuda")[None, :, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225], device="cuda")[None, :, None, None]

    def get(self, indices):
        b = (
            self.cache.index_select(0, indices)
            .to("cuda", non_blocking=True)
            .permute(0, 3, 1, 2)
            .float()
            / 255.0
        )
        return ((b[:, :3] - self.avg) / self.std).contiguous(
            memory_format=torch.channels_last
        ), b[:, 3:].contiguous()

    def batches(self, epoch):
        g = torch.Generator().manual_seed(14983 + self.seed * 1000 + epoch)
        return torch.randperm(self.n, generator=g).split(BATCH)
