"""Reproduce a named record using a local weight file and the target test split."""

from pathlib import Path
import argparse
import csv
import hashlib
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def records(filename):
    with (ROOT / "results" / filename).open("r", encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def checkpoint_for(run):
    files = records("provenance/checkpoints.csv")
    matches = [row for row in files if row["archive_pt_sha256"] == run["weight_sha256"]]
    if len(matches) != 1:
        raise ValueError("The experiment does not match a unique checkpoint")
    return matches[0]


def checksum(file):
    h = hashlib.sha256()
    with file.open("rb") as f:
        for piece in iter(lambda: f.read(2**20), b""):
            h.update(piece)
    return h.hexdigest()


def main():
    index = {r["id"]: r for r in records("index.csv")}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run", help="An id from results/index.csv, e.g. EORSSD_C_42 or transfer-ORSI-4199-R0"
    )
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("runs/tests"))
    parser.add_argument("--device", choices=["cuda", "cpu"])
    parser.add_argument(
        "--plan",
        action="store_true",
        help="Report files and settings without loading any weights",
    )
    args = parser.parse_args()
    if args.run not in index:
        parser.error("Unknown run. Use an ID from results/index.csv.")
    run = index[args.run]
    ckpt = checkpoint_for(run)
    test = args.data / run["target"] / "test"
    weights = args.weights / ckpt["release_filename"]
    work = args.out / run["id"]
    pred = work / "predictions"
    command = [
        sys.executable,
        str(ROOT / "predict.py"),
        "--dataset",
        run["target"],
        "--images",
        str(test / "Imgs"),
        "--weights",
        str(weights),
        "--out",
        str(pred),
        "--noise",
        run["inference_seed"],
        "--steps",
        run["steps"],
        "--variant",
        run["variant"],
    ]
    if args.device:
        command += ["--device", args.device]
    if run["study"] == "denoising":
        command += ["--trace"]
        pred = work / "predictions-trace" / run["output"]
    print(
        f"Run {args.run} | {weights.name} | {run['source']} -> {run['target']} | {run['images']} images",
        flush=True,
    )
    if args.plan:
        print(
            json.dumps(
                {
                    "run": run,
                    "weights": str(weights),
                    "input": str(test / "Imgs"),
                    "predictions": str(pred),
                },
                indent=2,
            )
        )
        return
    if not weights.is_file():
        parser.error(f"Obtain {weights.name} from the release and place it in {args.weights}")
    if checksum(weights) != ckpt["safetensors_sha256"]:
        parser.error("The local checkpoint does not match this archived experiment")
    if work.exists() and any(work.iterdir()):
        parser.error("Use a new --out folder to preserve earlier runs.")
    if not (test / "GT").is_dir():
        parser.error(f"Missing {test / 'GT'}. For unlabeled prediction, use predict.py.")
    subprocess.run(command, check=True)
    from evaluate import evaluate_dataset

    scores = evaluate_dataset(run["target"], test / "GT", pred)
    diff = {k: scores[k] - float(run[k]) for k in ("S_alpha", "F_beta_max", "E_xi_max", "MAE")}
    result = {"id": run["id"], "scores": scores, "new_minus_archive": diff}
    text = json.dumps(result, indent=2, allow_nan=False)
    (work / "comparison.json").write_text(text + "\n", encoding="utf8")
    print(text)


if __name__ == "__main__":
    main()
