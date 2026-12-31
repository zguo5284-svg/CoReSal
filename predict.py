"""Export one 8-bit saliency map per RGB image. No labels enter inference."""

import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file


def seed_for_image(dataset, stem, noise):
    key = f"{noise}\0{dataset}\0test\0{stem}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "little")


def png8(x):
    lo, hi = float(x.min()), float(x.max())
    if not np.isfinite(x).all():
        raise FloatingPointError("The prediction contains non-finite values")
    if lo == hi:
        return np.zeros_like(x, dtype=np.uint8)
    return np.clip((x - lo) * (256.0 / (hi - lo)), 0, 255).astype(np.uint8)


def save_map(tensor, size, dest):
    y = F.interpolate(tensor.float(), size=size, mode="bilinear", align_corners=False)
    pred = png8(y[0, 0].cpu().numpy())
    dest.parent.mkdir(exist_ok=True, parents=True)
    Image.fromarray(pred).save(dest, format="PNG")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        required=True,
        choices=("ORSSD", "EORSSD", "ORSI-4199"),
        help="Test dataset, including for transfer runs. Used to seed each image.",
    )
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument(
        "--weights", type=Path, required=True, help="CoReSal SafeTensors checkpoint"
    )
    parser.add_argument("--out", type=Path, required=True, help="New or empty directory")
    parser.add_argument(
        "--variant", default="C", help="C, R0, R1, R2, A, B or a frozen-C control (see README)"
    )
    parser.add_argument("--noise", type=int, default=42)
    parser.add_argument("--steps", type=int, default=10, choices=(5, 10, 15, 20))
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Also save pre/post predictions in a sibling directory ending in -trace",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    return parser.parse_args()


@torch.inference_mode()
def main():
    args = arguments()
    os.environ["CORESAL_VARIANT"] = args.variant
    from coresal.config import SIDE, CONTROLS
    from coresal.controls import install
    from coresal.diffusion import trajectory
    from coresal.model import CoReSal

    if args.device == "cuda":
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError(
                "The paper protocol requires a BF16-capable GPU. Use --device cpu for a smoke test."
            )
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    else:
        torch.set_num_threads(min(4, torch.get_num_threads()))
    images = sorted(
        p
        for p in args.images.iterdir()
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    if not images or len(set(p.stem for p in images)) != len(images):
        raise ValueError("Provide one RGB file per unique image stem")
    trace_dir = args.out.with_name(args.out.name + "-trace")
    for d in [args.out] + ([trace_dir] if args.trace else []):
        if d.exists() and any(d.iterdir()):
            raise FileExistsError(f"Refusing to mix predictions with an existing run in {d}")
    model = CoReSal()
    model.load_state_dict(load_file(str(args.weights), device="cpu"), strict=True)
    model.eval().requires_grad_(False).to(device=args.device, memory_format=torch.channels_last)
    if args.variant in CONTROLS:
        install(args.variant, model)

    history = []
    if args.trace:
        decode = model.decode

        def observe(*a, **kw):
            r = decode(*a, **kw)
            history.append((r["p"], r["corrected"]))
            return r

        model.decode = observe

    mean = torch.tensor([0.485, 0.456, 0.406], device=args.device)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=args.device)[None, :, None, None]
    for index, p in enumerate(images, 1):
        with Image.open(p) as image:
            w, h = image.size
            rgb = np.array(image.convert("RGB").resize((SIDE, SIDE), Image.Resampling.BILINEAR))
        tensor = torch.from_numpy(rgb).to(args.device).float().permute(2, 0, 1)[None] / 255.0
        x = ((tensor - mean) / std).contiguous(memory_format=torch.channels_last)
        torch.manual_seed(seed_for_image(args.dataset, p.stem, args.noise))
        history.clear()
        tail = trajectory(model, model.encode(x), steps=args.steps)
        filename = p.stem + ".png"
        save_map(tail[-1]["corrected"], (h, w), args.out / filename)
        if args.trace:
            for i, (before, after) in enumerate(history, 1):
                save_map(after, (h, w), trace_dir / f"step{i:02d}" / filename)
                if i > args.steps - 3:
                    save_map(before, (h, w), trace_dir / f"pre{i:02d}" / filename)
        if index % 50 == 0 or index == len(images):
            print(f"{index}/{len(images)} images", flush=True)


if __name__ == "__main__":
    main()
