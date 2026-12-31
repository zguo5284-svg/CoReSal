"""Evaluate saliency PNGs using the formulas in MathLee/MatlabEvaluationTools."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image


TEST_COUNTS = {"ORSSD": 200, "EORSSD": 600, "ORSI-4199": 2199}
EPS = np.finfo(np.float64).eps
AUTHOR_EVALUATOR = "https://github.com/MathLee/MatlabEvaluationTools"

# MATLAB's descending colon range fills from both endpoints.
THRESHOLDS = np.concatenate(
    (
        1.0 - np.arange(128) * (1.0 / 255),
        np.arange(127, -1, -1) * (1.0 / 255),
    )
)


def load_png(path):
    with Image.open(path) as image:
        if image.format != "PNG":
            raise ValueError(f"Expected PNG data in {path}")
        # Pillow's older versions expose 16-bit grayscale PNGs as signed I.
        samples = np.asarray(image)
        if image.mode == "I":
            samples = samples.astype(np.uint16)
        return samples


def mask_from_png(path):
    samples = load_png(path)
    if samples.ndim == 3:
        if samples.shape[2] >= 3:
            weights = [0.298936021293775, 0.587043074451121, 0.114020904255103]
            samples = np.floor(samples[:, :, :3] @ weights + 0.5)
        else:
            samples = samples[:, :, 0]
    return samples if samples.dtype == np.bool_ else samples > 128


def saliency_from_png(path):
    samples = load_png(path)
    if samples.ndim == 3:
        samples = samples[:, :, 0]
    scale = 1 if samples.dtype == np.bool_ else np.iinfo(samples.dtype).max
    saliency = samples.astype(np.float64) / scale
    low = saliency.min()
    high = saliency.max()
    if low == high:
        # mapminmax leaves constant rows unchanged.
        return saliency, True
    saliency = (saliency - low) * (1.0 / (high - low))
    return np.clip(saliency, 0, 1), False


def object_score(values):
    mean = values.mean()
    std = values.std(ddof=1) if values.size > 1 else 0.0
    return 2 * mean / (mean**2 + 1.0 + std + EPS)


def region_ssim(saliency, mask):
    target = mask.astype(np.float64)
    x = saliency.mean()
    y = target.mean()
    centered_saliency = saliency - x
    centered_target = target - y
    denominator = mask.size - 1 + EPS
    var_x = np.square(centered_saliency).sum() / denominator
    var_y = np.square(centered_target).sum() / denominator
    covariance = (centered_saliency * centered_target).sum() / denominator
    alpha = 4 * x * y * covariance
    beta = (x**2 + y**2) * (var_x + var_y)
    if alpha != 0:
        return alpha / (beta + EPS)
    return float(beta == 0)


def structure_measure(saliency, mask, foreground_count):
    if foreground_count == 0:
        return 1.0 - saliency.mean(), False
    if foreground_count == mask.size:
        return saliency.mean(), False

    foreground_fraction = foreground_count / mask.size
    objects = foreground_fraction * object_score(saliency[mask]) + (
        1 - foreground_fraction
    ) * object_score(1.0 - saliency[~mask])

    height, width = mask.shape
    # MATLAB's one-based centroid rounds positive half-integers upward.
    x = math.floor(np.dot(mask.sum(axis=0), np.arange(1, width + 1)) / foreground_count + 0.5)
    y = math.floor(np.dot(mask.sum(axis=1), np.arange(1, height + 1)) / foreground_count + 0.5)
    quadrants = (
        np.s_[:y, :x],
        np.s_[:y, x:],
        np.s_[y:, :x],
        np.s_[y:, x:],
    )
    region_score = 0.0
    empty_quadrant = False
    for area in quadrants:
        region_mask = mask[area]
        if region_mask.size == 0:
            # A zero-area quadrant has zero weight in S_region.
            empty_quadrant = True
            continue
        region_score += region_mask.size / mask.size * region_ssim(saliency[area], region_mask)
    return max(0.0, 0.5 * (objects + region_score)), empty_quadrant


def threshold_curves(saliency, mask, foreground_count):
    foreground = np.sort(saliency[mask])
    background = np.sort(saliency[~mask])

    # Fmeasure_calu uses >=. Enhancedmeasure receives a mask formed with >.
    true_positive = foreground.size - np.searchsorted(foreground, THRESHOLDS, side="left")
    false_positive = background.size - np.searchsorted(background, THRESHOLDS, side="left")
    f_curve = np.zeros_like(THRESHOLDS)
    valid = true_positive > 0
    precision = true_positive[valid] / (true_positive[valid] + false_positive[valid])
    recall = true_positive[valid] / foreground_count
    f_curve[valid] = 1.3 * precision * recall / (0.3 * precision + recall)

    true_positive = foreground.size - np.searchsorted(foreground, THRESHOLDS, side="right")
    false_positive = background.size - np.searchsorted(background, THRESHOLDS, side="right")
    predicted_count = true_positive + false_positive
    if foreground_count == 0:
        enhanced_sum = mask.size - predicted_count
    elif foreground_count == mask.size:
        enhanced_sum = predicted_count
    else:
        mean_pred = predicted_count / mask.size
        mean_gt = foreground_count / mask.size
        parts = (
            (true_positive, 1.0 - mean_pred, 1.0 - mean_gt),
            (false_positive, 1.0 - mean_pred, -mean_gt),
            (foreground_count - true_positive, -mean_pred, 1.0 - mean_gt),
            (background.size - false_positive, -mean_pred, -mean_gt),
        )
        enhanced_sum = np.zeros_like(THRESHOLDS)
        for count, pred_bias, gt_bias in parts:
            alignment = 2 * gt_bias * pred_bias / (gt_bias**2 + pred_bias**2 + EPS)
            enhanced_sum += count * np.square(1 + alignment) / 4

    return f_curve, enhanced_sum / (mask.size - 1 + EPS)


def png_files(directory):
    return {
        path.name: path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() == ".png"
    }


def evaluate_dataset(dataset, mask_directory, prediction_directory):
    masks = png_files(mask_directory)
    predictions = png_files(prediction_directory)
    missing = sorted(masks.keys() - predictions.keys())
    unexpected = sorted(predictions.keys() - masks.keys())
    expected_count = TEST_COUNTS[dataset]
    if len(masks) != expected_count or missing or unexpected:
        raise ValueError(
            f"{dataset}: expected {expected_count} paired PNGs, "
            f"found {len(masks)} masks and {len(predictions)} predictions. "
            f"Missing predictions: {missing[:5]}. Unexpected predictions: {unexpected[:5]}."
        )

    s_scores, mae_scores, f_curves, e_curves = [], [], [], []
    constant_predictions = 0
    empty_quadrant_pairs = 0
    for name in sorted(masks):
        mask = mask_from_png(masks[name])
        saliency, constant = saliency_from_png(predictions[name])
        if saliency.shape != mask.shape:
            raise ValueError(
                f"{dataset}/{name}: prediction dimensions {saliency.shape} "
                f"differ from mask dimensions {mask.shape}"
            )
        foreground_count = np.count_nonzero(mask)
        score, empty_quadrant = structure_measure(saliency, mask, foreground_count)
        f_curve, e_curve = threshold_curves(saliency, mask, foreground_count)
        s_scores.append(score)
        mae_scores.append(np.abs(saliency - mask).mean())
        f_curves.append(f_curve)
        e_curves.append(e_curve)
        constant_predictions += constant
        empty_quadrant_pairs += empty_quadrant

    # The reference averages across images before taking each curve's maximum.
    return {
        "image_count": len(masks),
        "S_alpha": float(np.mean(s_scores)),
        "F_beta_max": float(np.mean(f_curves, axis=0).max()),
        "E_xi_max": float(np.mean(e_curves, axis=0).max()),
        "MAE": float(np.mean(mae_scores)),
        "constant_predictions": constant_predictions,
        "empty_quadrant_pairs": empty_quadrant_pairs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        nargs=3,
        action="append",
        required=True,
        metavar=("NAME", "MASK_DIR", "PREDICTION_DIR"),
        help="Dataset and corresponding test PNG directories. Repeat for multiple datasets.",
    )
    parser.add_argument("--output", type=Path, help="Write the metrics JSON to this path.")
    args = parser.parse_args()

    results = {}
    for name, masks, predictions in args.dataset:
        if name not in TEST_COUNTS:
            parser.error(f"Unknown dataset {name!r}. Expected one of {', '.join(TEST_COUNTS)}.")
        if name in results:
            parser.error(f"Duplicate dataset {name!r}.")
        try:
            results[name] = evaluate_dataset(name, Path(masks), Path(predictions))
        except (ValueError, OSError) as error:
            parser.error(str(error))

    report = json.dumps(
        {"formula_reference": AUTHOR_EVALUATOR, "datasets": results},
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
