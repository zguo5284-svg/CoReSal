# Reproducing CoReSal

## Inputs and dependencies

Use the official splits from the providers of [ORSSD](https://li-chongyi.github.io/proj_optical_saliency.html), [EORSSD](https://github.com/rmcong/DAFNet_TIP20) and [ORSI-4199](https://github.com/wchao1213/ORSI-SOD). Use the original file stems, including spaces and zero padding. Per-image inference seeds depend on these names.

```text
data/
  EORSSD/
    train/
      Imgs/    # 1,400 RGB files
      GT/      # 1,400 matching PNG masks
    test/
      Imgs/    # 600 RGB files
      GT/      # 600 matching PNG masks
```

Use the same layout for ORSSD (600/200) and ORSI-4199 (2,000/2,199). The prediction command only needs the test RGB directory. Scoring only needs predicted PNGs and test masks. The training command only reads the training split.

- **Backbone initialization.** Obtain `pvt_v2_b4_m.pth` from the training instructions in [MathLee/IPDiff](https://github.com/MathLee/IPDiff/tree/3c711bdf05dbb65db5efee194a28df42e968d61d). Its expected SHA-256 is `d91bbdd26068cbabcadb3e10db5fd04ee56028fc431da5d2fd5e92c2207de300`. The loader checks the digest and drops the classification layer. Inference uses a complete CoReSal state and needs no ImageNet file.
- **Source dependency.** Use the exact commit shown in the [README](../README.md). Set `CORESAL_IPDIFF_ROOT` to the checkout path if it is outside `external/IPDiff`. The [adapter](../coresal/upstream.py) verifies the two files with line endings normalized, loads the IRAM classes and the SSIM loss, and places the FFT mask on the input device. The original [pytorch-ssim](https://github.com/Po-Hsun-Su/pytorch-ssim) implementation is credited in the upstream file.
- **Hardware.** Training uses one BF16-capable CUDA device per experiment. The eight resized views are cached in host memory. The largest split requires about 7.4 GiB for this cache alone. The historical environment used Linux, Python 3.9, PyTorch 2.1.1 and CUDA 12.1. The CPU instructions are for checking portability.

## Training protocol

| Split | Training images | Views per epoch | Updates per epoch | Total updates |
|:--|--:|--:|--:|--:|
| ORSSD | 600 | 4,800 | 300 | 45,000 |
| EORSSD | 1,400 | 11,200 | 700 | 105,000 |
| ORSI-4199 | 2,000 | 16,000 | 1,000 | 150,000 |

Each source contributes the original view, three quarter-turn rotations, a horizontal reflection and three rotations of that reflection. The seven transformed RGB views use JPEG quality 75 and masks use PNG. The public loader generates the same view sequence in memory. It decodes the original bytes directly and resizes to 352 × 352. Training uses batch size 16, AdamW, weight decay 0.01, gradient clipping at norm 1 and per-update cosine annealing from 1e-4 to 1e-6.

1. Epochs 1–30 train the base mask and regional prediction heads where present.
2. Epochs 31–100 introduce correction with a 20-epoch strength ramp. The full configuration also receives explicit supervision of the error and control signals.
3. Epochs 101–150 use a 10-step trajectory on four samples every fourth batch. Gradients pass through the final three denoising steps. A, B and C set the trajectory coefficient to 0.50, 0 and 0.10, respectively. B consumes the corresponding noise draws without running the auxiliary trajectory.

The final epoch is fixed in advance. `train.py` writes the model-only `epoch-150.safetensors`, epoch losses and a resumable local optimizer checkpoint. Use `--resume` with the same arguments to resume at the next epoch boundary. The original experiments also supported mid-epoch infrastructure restarts. The public runner keeps an epoch-level checkpoint for portability.

## Training variants

| `--variant` | Difference from C |
|:--|:--|
| C | Full model, trajectory coefficient 0.10 |
| R0 | Remove the region, direction and control heads and the regional update during training and inference |
| R1 | Collapse each coverage interval to its midpoint |
| R2 | Remove explicit error supervision from both the single-step and trajectory objectives |
| A | Set trajectory coefficient to 0.50 |
| B | Omit trajectory supervision while matching the auxiliary random draws |

Run C, R0, R1 and R2 separately on EORSSD with training seeds 42, 123 and 2026. The ORSI-4199 comparison uses C and R0 at seed 42. Each variant retains shared-parameter initialization order. Historical seed-42 EORSSD R0–R2 runs resumed compatible earlier training states before trajectory supervision started. The public commands allow a fresh run from the same initialization. The subsequent seeds were trained independently.

For the matched A/B/C experiment, train C once and branch A and B from its epoch-100 state. The final 50 epochs start from identical weights, optimizer state and generator state. Use a fresh output directory for each run.

```bash
for v in A B; do
  CUDA_VISIBLE_DEVICES=0 python train.py --dataset EORSSD --variant "$v" --seed 42 \
    --pvt weights/pvt_v2_b4_m.pth --train data/EORSSD/train \
    --branch runs/EORSSD_C_42/epoch-100.pt --out "runs/EORSSD_${v}_42"
done
```

## Inference controls and analyses

Use a fresh Python process and an empty output directory per intervention. R0–R2 require their own training weights. The 11 controls below all take the **same EORSSD C checkpoint**. The weights stay fixed.

| Option | Intervention |
|:--|:--|
| I00 | Disable both mass correction and redistribution |
| I10 | Retain only mass correction |
| I01 | Retain only redistribution |
| I-D | Spread the local correction capacity within 4 × 4 blocks |
| I-G | Replace spatially varying gates by their mean over allowed cells |
| I-E | Weight all three scales equally |
| I16 | Use only the 16 × 16 scale |
| I-V | Disable the hard veto |
| I-P | Disable peak protection |
| I-L | Apply the update only at the last step |
| I-Q | Zero the image cross-attention projection residuals |

```bash
python predict.py --dataset EORSSD --variant I00 --images data/EORSSD/test/Imgs \
  --weights weights/CoReSal-EORSSD.safetensors --out predictions/EORSSD_I00_42
python predict.py --dataset EORSSD --variant C --images data/EORSSD/test/Imgs \
  --weights weights/CoReSal-ORSI-4199.safetensors --out predictions/transfer-ORSI-4199-C
```

- **Sampling.** Use `--steps 5`, `10`, `15` or `20`. Keep the correction tail at three steps. The reference timing was measured on an RTX 4080 SUPER. The mean FPS and aggregate throughput occupy different columns in the [efficiency table](../results/efficiency/efficiency.csv).
- **Inference randomness.** Use `--noise 42` through `--noise 46` for fixed EORSSD C and R0 training-seed-42 weights. The two models share the image-specific seed for each noise setting.
- **Transfer.** Use source weights directly, setting `--dataset` to EORSSD. The source is ORSI-4199 for C and R0 and ORSSD for C. There is no target fine-tuning.
- **Denoising.** With `--trace --steps 10` the sibling trace folder contains 10 post-step maps and the three maps immediately before correction. At steps 8–10 the paired maps share the same decoder evaluation.
- **Export.** Restore original resolution with bilinear interpolation. Apply image-wise min–max normalization, multiply by 256, clip to [0, 255] and truncate to uint8. Constant predictions map to zero. F uses a ≥ threshold and E uses a strict > threshold following the reference evaluator. β² = 0.3 and α = 0.5.

The evaluation script checks the official image counts. Differences in CUDA kernels, Pillow, OpenCV, precision and preprocessing can affect retraining or new sampling. To verify the historical numbers exactly, score the released 8-bit maps with the original masks.

## Integrity and local tests

The [checkpoint directory](../results/provenance/README.md) maps all training runs to release filenames. The 17 public states were exported as tensors only, then reloaded and compared element by element with the original epoch-150 tensors. The release was tested with CPU forward passes on all states, small-batch gradient checks for each training configuration and all 11 inference interventions. The historical experiment records come from the original GPU runs.

```bash
python -m unittest discover -s tests -v
python verify_results.py
python verify_results.py --downloads downloads
python reproduce.py trace10_step08 --plan
```

The unit tests cover conservation under redistribution, coverage bounds, peak protection, direction agreement, threshold conventions, image seeding and checkpoint selection. They need the inference dependencies and no dataset. The results checker only needs the Python standard library. The optional download check verifies the SHA-256 of every recognized file in the selected directory.
