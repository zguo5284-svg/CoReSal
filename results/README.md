# Experimental records

[Main metrics](main.csv) · [All evaluated outputs](index.csv) · [Weights and PNG archives](https://github.com/zguo5284-svg/CoReSal/releases/tag/v1.0.0)

The index contains 61 output sets from the final CoReSal study. Each ID names one row of aggregate scores, one [per-image CSV](per_image) and one directory in the release archives. Repeated predictions, intermediate denoising stages and before/after maps appear separately. The 42,995 maps include repeated evaluations of the same test images.

## Finding the results

| Question | Files |
|:--|:--|
| What are the three single-run test scores? | [Main results](main.csv), [independent PNG re-scoring](provenance/png_rescore.csv) |
| Which baselines are listed in the comparison? | [36 published methods](comparison/literature.csv), [bibliography](comparison/references.bib) |
| How much does inference cost? | [Parameters, FLOPs, latency and memory](efficiency/efficiency.csv), [timing blocks](efficiency/measurement_blocks.csv), [sampling](efficiency/sampling.csv) |
| Does the model transfer to EORSSD? | [Direct transfer](transfer/transfer.csv), [overlap](transfer/overlap.csv), [matched pairs](transfer/overlap_pairs.csv), [sensitivity](transfer/sensitivity.csv) |
| What changes when training components are removed? | [C vs. R0/R1/R2](ablations/four_models.csv), [paired intervals](ablations/C_vs_R_simultaneous.csv), [diagnostics](ablations) |
| What changes under frozen-weight interventions? | [11 controls and reference](ablations/inference.csv), [mechanism statistics](ablations/mechanisms.csv) |
| How does the trajectory weight affect performance? | [A/B/C](trajectory_weight/ABC_600_summary.csv), [paired differences](trajectory_weight/A_B_C_paired.csv) |
| How much variation comes from training? | [12 runs](seeds/individual.csv), [means and sample SDs](seeds/summary.csv), [paired gains](seeds/gains.csv) |
| What happens during denoising and correction? | [Steps](mechanisms/denoising.csv), [error reduction and introduction](mechanisms/correction.csv), [regional changes](mechanisms/by_region.csv), [interval bins](mechanisms/width_bins.csv) |
| How much variation comes from the inference noise? | [Five inference seeds per model](inference_noise/noise.csv), [paired statistics](inference_noise/paired.csv) |
| Which cases are shown in the qualitative analysis? | [Case identifiers and error decomposition](qualitative/cases.csv), [region coordinates and corrections](qualitative/regions.csv) |
| What do the training curves look like? | [150-epoch histories](convergence/epochs.csv), [loss components](convergence/components.csv), [plots](plots) |
| What was tried before the final configuration? | [Historical controls](exploratory), kept separate from the final protocol |

## Release layout

Each output directory contains `scores.json`, `per_image.csv`, `curves.npz` and `predictions/*.png`. The arrays `F` and `E` have one row per image and 256 columns. `keys` and `thresholds` give the row and column order. All arrays can be loaded with `numpy.load(path, allow_pickle=False)`. Read image names as strings to preserve leading zeros.

| Archive | Sets | Maps | Contents |
|:--|--:|--:|:--|
| [CoReSal-main.zip](https://github.com/zguo5284-svg/CoReSal/releases/download/v1.0.0/CoReSal-main.zip) | 3 | 2,999 | C on ORSSD, EORSSD and ORSI-4199 with training seed 42 |
| [CoReSal-ablations.zip](https://github.com/zguo5284-svg/CoReSal/releases/download/v1.0.0/CoReSal-ablations.zip) | 14 | 9,999 | A and B, the remaining EORSSD seed runs, and ORSI-4199 R0 |
| [CoReSal-controls.zip](https://github.com/zguo5284-svg/CoReSal/releases/download/v1.0.0/CoReSal-controls.zip) | 11 | 6,600 | Inference interventions on the same EORSSD C weights |
| [CoReSal-analysis.zip](https://github.com/zguo5284-svg/CoReSal/releases/download/v1.0.0/CoReSal-analysis.zip) | 20 | 15,597 | 9 sampling runs, 8 additional noise runs, 3 transfers |
| [CoReSal-denoising.zip](https://github.com/zguo5284-svg/CoReSal/releases/download/v1.0.0/CoReSal-denoising.zip) | 13 | 7,800 | Steps 1–10 and pre-correction outputs at steps 8–10 on EORSSD |

## Interpretation

- `S_alpha` and `MAE` are image means. The maxima of the two dataset-mean threshold curves give `F_beta_max` and `E_xi_max`. Per-image F and E columns use the respective dataset-wide maximizing thresholds. Averaging per-image maxima would produce different results.
- `MAE_foreground` and `MAE_background` are missing foreground and excess background contributions, each normalized by the total image area. They sum to the image MAE. The component diagnostics also report continuous pre-export maps, for which the pixel grid and normalization can differ from final PNG scoring.
- In `seeds/gains.csv`, a positive gain favors C. This reverses the sign of the raw C-minus-control difference for MAE. The training-seed study fixes inference at 42. The inference-noise study fixes training at 42.
- The comparison table contains selected literature values compiled from Table 1 of [Li et al., IPDiff](https://doi.org/10.1007/s11263-026-02931-y). Empty cells denote unavailable measurements. Baseline costs come from their reporting protocols and do not constitute a common-hardware benchmark. The scope of the comparison is limited to the listed methods.
- Official splits are retained. The [overlap audit](transfer/overlap.csv) found matches between the ORSSD and EORSSD test sets, including visually similar pairs. See [subset results](transfer/sensitivity.csv) before interpreting the ORSSD → EORSSD numbers. The transfer models received no EORSSD fine-tuning.
- The `weight_sha256` values in the index refer to the original training checkpoints. The public SafeTensors files contain only model tensors. Their byte hashes differ from the original serialized training files. Use the [checkpoint mapping](provenance/checkpoints.csv) to relate the two.
- The [source fingerprints](provenance/source_sha256.json) identify the archived numerical sources. The public distribution uses a portable package layout, so the fingerprints refer to the pre-packaging files.

The images and masks distributed by the dataset authors, third-party predictions, optimizer states and private infrastructure logs are excluded. The test image identifiers, model predictions and quantitative records remain available for verification.
