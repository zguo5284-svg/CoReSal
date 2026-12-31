"""Train a CoReSal configuration on one official training split for 150 epochs."""

import argparse
import csv
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, choices=("ORSSD", "EORSSD", "ORSI-4199"))
    p.add_argument(
        "--train", required=True, type=Path, help="Official training folder with Imgs/ and GT/"
    )
    p.add_argument("--pvt", type=Path, required=True, help="ImageNet PVT-v2-B4-M state dict")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--variant", choices=("A", "B", "C", "R0", "R1", "R2"), default="C")
    source = p.add_mutually_exclusive_group()
    source.add_argument(
        "--resume", action="store_true", help="Restore the last completed epoch in --out"
    )
    source.add_argument(
        "--branch", type=Path, help="Start A/B/C from the common epoch-100.pt checkpoint"
    )
    return p.parse_args()


def save_checkpoint(path, payload):
    tmp = path.with_suffix(".pt.partial")
    torch.save(payload, tmp)
    tmp.replace(path)


def seed_run(value):
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expose one BF16-capable GPU with CUDA_VISIBLE_DEVICES.")
    random.seed(value)
    torch.set_num_threads(1)
    np.random.seed(value)
    torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False


def set_determinism(enabled):
    torch.backends.cudnn.deterministic = enabled
    torch.use_deterministic_algorithms(enabled, warn_only=True)


def main():
    args = arguments()
    os.environ["CORESAL_VARIANT"] = args.variant
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    from coresal.config import EPOCHS, BATCH, WEIGHTS, PVT_SHA, SIDE
    from coresal.data import Images
    from coresal.encoder import init_pretrained
    from coresal.model import CoReSal
    from coresal.optimization import train_step, BASE_LR, DECAY

    if not __debug__:
        raise RuntimeError("Use Python without -O so that consistency checks are active.")
    if args.out.exists() and any(args.out.iterdir()) and not args.resume:
        raise FileExistsError("Use a new run directory, or --resume for the same run.")
    if args.branch and args.variant not in {"A", "B", "C"}:
        raise ValueError("Only A, B and C can share the same first 100 epochs.")
    args.out.mkdir(parents=True, exist_ok=True)
    set_determinism(False)
    seed_run(args.seed)
    model = CoReSal()
    init_pretrained(model.encoder.rgb, args.pvt)
    model.cuda().to(memory_format=torch.channels_last).train()
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=BASE_LR,
        weight_decay=DECAY,
        foreach=True,
        fused=False,
    )
    data = Images(args.train, args.dataset, args.seed)
    n = data.n // BATCH
    total = n * EPOCHS
    weight = WEIGHTS[args.variant]
    cfg = dict(
        dataset=args.dataset,
        seed=args.seed,
        variant=args.variant,
        trajectory_weight=weight,
        train_views=data.n,
        train_checksum=data.digest,
        steps_per_epoch=n,
        epochs=EPOCHS,
        batch=BATCH,
        resolution=SIDE,
        pretrained_sha256=PVT_SHA,
    )
    print(json.dumps(cfg, indent=2), flush=True)
    latest = args.out / "latest.pt"
    history = []
    start = 0
    if args.resume or args.branch:
        record = torch.load(args.branch or latest, map_location="cpu", weights_only=True)
        previous = record["config"].copy()
        start = record["epoch"]
        if args.branch:
            if start != 100 or previous["variant"] not in {"A", "B", "C"}:
                raise ValueError("Expected a matched A/B/C epoch-100 checkpoint.")
            previous.update(variant=args.variant, trajectory_weight=weight)
        if previous != cfg or not 0 <= start <= EPOCHS:
            raise ValueError("Configuration, data or epoch mismatch.")
        model.load_state_dict(record["model"], strict=True)
        opt.load_state_dict(record["optimizer"])
        history = record["history"]
        torch.set_rng_state(record["cpu_rng"])
        torch.cuda.set_rng_state(record["cuda_rng"])
        del record
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    for epoch in range(start + 1, EPOCHS + 1):
        set_determinism(epoch >= 101)
        sums = np.zeros(5)
        for j, ids in enumerate(data.batches(epoch), 1):
            update = (epoch - 1) * n + j - 1
            vals, grad, lr = train_step(model, opt, data, ids, epoch, j, update, total, weight)
            sums += vals
            if j % 100 == 0 or j == n:
                print(
                    f"epoch {epoch}/{EPOCHS} batch {j}/{n} loss {sums[0] / j:.6f} grad {grad:.4f} lr {lr:.7g}",
                    flush=True,
                )
        history.append(
            dict(
                epoch=epoch,
                **dict(
                    zip(["total", "base", "region", "error", "trajectory"], (sums / n).tolist())
                ),
            )
        )
        payload = dict(
            config=cfg,
            epoch=epoch,
            model=model.state_dict(),
            optimizer=opt.state_dict(),
            cpu_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(),
            history=history,
        )
        save_checkpoint(latest, payload)
        if epoch == 100 and args.variant in {"A", "B", "C"}:
            save_checkpoint(args.out / "epoch-100.pt", payload)
        with (args.out / "epochs.csv").open("w", encoding="utf-8", newline="") as f:
            log = csv.DictWriter(f, fieldnames=list(history[0]))
            log.writeheader()
            log.writerows(history)
        del payload
    dest = args.out / "epoch-150.safetensors"
    temp = dest.with_suffix(".partial")
    save_file(
        {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(temp)
    )
    temp.replace(dest)
    print("Saved", dest)


if __name__ == "__main__":
    main()
