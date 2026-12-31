"""Check every per-image result with the standard library. Optionally verify release files."""

import argparse
import csv
import hashlib
import math
from pathlib import Path
from statistics import fmean, stdev

ROOT = Path(__file__).resolve().parent / "results"
METRICS = ("S_alpha", "F_beta_max", "E_xi_max", "MAE")
PER_IMAGE = ("S_alpha", "F_at_shared_threshold", "E_at_shared_threshold", "MAE")
COUNTS = {"ORSSD": 200, "EORSSD": 600, "ORSI-4199": 2199}


def table(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def expect(ok, msg):
    if not ok:
        raise ValueError(msg)


def same(a, b, msg):
    expect(math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-10), f"{msg}: {a} vs {b}")


def check_results():
    records = table("index.csv")
    lookup = {x["id"]: x for x in records}
    expect(len(lookup) == len(records) == 61, "Unexpected number of outputs")
    expect(
        table("main.csv") == [x for x in records if x["study"] == "main"],
        "Main results differ from the index",
    )
    audit = {x["id"]: x for x in table("provenance/png_rescore.csv")}
    expect(set(audit) == set(lookup), "Incomplete PNG score audit")
    total = 0
    for name, rec in lookup.items():
        rows = table(f"per_image/{name}.csv")
        expect(
            len(rows)
            == len({r["image"] for r in rows})
            == COUNTS[rec["target"]]
            == int(rec["images"]),
            name,
        )
        total += len(rows)
        for r in rows:
            same(r["MAE"], float(r["MAE_foreground"]) + float(r["MAE_background"]), name)
            expect(len(bytes.fromhex(r["png_sha256"])) == 32, "Missing PNG checksum")
        for col, metric in zip(PER_IMAGE, METRICS):
            same(fmean(float(r[col]) for r in rows), rec[metric], name + " " + metric)
            same(rec[metric], audit[name][metric], name + " PNG audit")
    for r in table("seeds/summary.csv"):
        matched = [lookup[f"EORSSD_{r['variant']}_{seed}"] for seed in (42, 123, 2026)]
        for k in METRICS:
            vals = [float(v[k]) for v in matched]
            same(fmean(vals), r[k + "_mean"], "Training-seed mean")
            same(stdev(vals), r[k + "_sample_SD"], "Training-seed SD")
    for row in table("efficiency/sampling.csv"):
        ds, steps = row["dataset"], int(row["steps"])
        key = f"{ds}_C_42" if steps == 10 else f"steps-{ds}-{steps:02d}"
        for k in METRICS:
            same(row[k], lookup[key][k], key)
    for row in table("ablations/inference.csv") + table("ablations/trajectory.csv"):
        key = f"EORSSD_{row['group']}_42"
        for k in METRICS:
            same(row[k], lookup[key][k], key)
    for row in table("inference_noise/noise.csv"):
        noise, variant = row["inference_seed"], row["model"]
        key = f"EORSSD_{variant}_42" if noise == "42" else f"noise-{noise}-{variant}"
        for k in METRICS:
            same(row[k], lookup[key][k], key)
    for row in table("transfer/transfer.csv"):
        if row["scope"] == "full":
            key = f"transfer-{row['source']}-{row['model']}"
            for k in METRICS:
                same(row[k], lookup[key][k], key)
    print(f"Verified {len(records)} outputs, {total:,} image scores and all four metrics.")


def check_files(directory):
    sums = (ROOT / "provenance/SHA256SUMS").read_text(encoding="utf8").splitlines()
    checked = 0
    for line in sums:
        expected, filename = line.split("  ", 1)
        path = directory / filename
        if not path.is_file():
            continue
        h = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                h.update(block)
        expect(h.hexdigest() == expected, filename + " failed SHA-256 verification")
        print("OK", filename)
        checked += 1
    expect(checked > 0, "No recognized release files in this directory")
    print(f"Verified {checked} downloaded files. Unavailable files were skipped.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--downloads", type=Path, help="Check any release files present in this folder"
    )
    args = parser.parse_args()
    check_results()
    if args.downloads:
        check_files(args.downloads)
