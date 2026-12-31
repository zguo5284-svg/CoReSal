# CoReSal

**Coverage-Guided Diffusion Refinement for Salient Object Detection in Optical Remote Sensing Images**

[Model weights and predictions](https://github.com/zguo5284-svg/CoReSal/releases/tag/v1.0.0) · [17 checkpoints](results/provenance/README.md) · [Experiment index](results/index.csv) · [Results guide](results/README.md) · [Reproduction protocol](docs/reproduction.md)

CoReSal predicts how much foreground belongs in a region and where it should be placed. A single RGB encoding conditions the diffusion decoder. Coverage intervals at three spatial scales constrain the correction, and explicit error supervision trains the model to distinguish missing foreground from excess response. The last three denoising steps can adjust foreground mass and redistribute it within a region.

## Main results

Each row uses a separate model trained for 150 epochs on the full official training split. These are single runs with training seed 42, inference seed 42, 352 × 352 input, 10 reverse steps and no test-time augmentation. The evaluation includes all official test entries.

| Dataset | Train | Test | Sα ↑ | max Fβ ↑ | max Eξ ↑ | MAE ↓ | Checkpoint |
|:--|--:|--:|--:|--:|--:|--:|:--|
| EORSSD | 1,400 | 600 | 0.948090 | 0.900053 | 0.983656 | 0.004949 | [EORSSD](https://github.com/zguo5284-svg/CoReSal/releases/download/v1.0.0/CoReSal-EORSSD.safetensors) |
| ORSSD | 600 | 200 | 0.953800 | 0.926508 | 0.987287 | 0.006673 | [ORSSD](https://github.com/zguo5284-svg/CoReSal/releases/download/v1.0.0/CoReSal-ORSSD.safetensors) |
| ORSI-4199 | 2,000 | 2,199 | 0.884810 | 0.880845 | 0.950180 | 0.028027 | [ORSI-4199](https://github.com/zguo5284-svg/CoReSal/releases/download/v1.0.0/CoReSal-ORSI-4199.safetensors) |

[Full precision](results/main.csv) · [Three training seeds on EORSSD](results/seeds/summary.csv) · [Independent re-scoring of the archived PNGs](results/provenance/png_rescore.csv)

The EORSSD seed-42 results informed the choice of C. Seeds 123 and 2026 are subsequent replications. Across the three paired training seeds, mean EORSSD MAE was 0.004965 for C and 0.005396 for R0. For ORSI-4199 weights evaluated directly on EORSSD, R0 scored better than C on all four metrics. See the [transfer results and overlap checks](results/transfer).

![Paired gains of CoReSal over the three controls across EORSSD training seeds](results/plots/fig09_paired_seeds.png)

## Verify the reported results without a GPU

Download the [main predictions](https://github.com/zguo5284-svg/CoReSal/releases/download/v1.0.0/CoReSal-main.zip) and extract them under `downloads/`. Use the original PNG ground truth from the dataset providers. No model weights or external model code are needed for scoring.

```bash
python -m pip install numpy Pillow
python verify_results.py
python evaluate.py --dataset EORSSD data/EORSSD/test/GT downloads/EORSSD_C_42/predictions
```

`verify_results.py` checks the committed per-image measurements against the 61 score records. For a full re-evaluation from pixels, run `evaluate.py` with the dataset, original test mask directory and corresponding prediction directory. The 61 records include intermediate steps and repeated tests of the same images.

## Run CoReSal

Clone this repository and run commands from its root. The model uses the IRAM and SSIM implementations in the authors' [IPDiff repository](https://github.com/MathLee/IPDiff). The loader checks both source digests. It reads only the required definitions from the pinned checkout.

```bash
git clone https://github.com/zguo5284-svg/CoReSal.git
cd CoReSal
git clone https://github.com/MathLee/IPDiff.git external/IPDiff
git -C external/IPDiff checkout 3c711bdf05dbb65db5efee194a28df42e968d61d
```

For the original single-GPU protocol, use a Python 3.9 environment and a BF16-capable CUDA device. For CPU checks in a separate Python 3.12 environment, use `python -m pip install -r requirements-inference.txt` instead of the following GPU installation commands.

```bash
python -m pip install torch==2.1.1 torchvision==0.16.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

Download the chosen checkpoint into `weights/`. Set `--dataset` to the **test dataset** for the per-image random seed. The model consumes only RGB files. CPU inference uses FP32 and may differ from the published CUDA outputs.

```bash
python predict.py --dataset EORSSD --images data/EORSSD/test/Imgs \
  --weights weights/CoReSal-EORSSD.safetensors --out predictions/EORSSD_C_42
python evaluate.py --dataset EORSSD data/EORSSD/test/GT predictions/EORSSD_C_42
```

### Repeat a named experiment

Use a run ID from the [index](results/index.csv). The first command prints the required files without running the model. The second checks the weight digest, predicts the target test images and writes the four differences from the archived scores to `runs/tests/EORSSD_C_42/comparison.json`.

```bash
python reproduce.py EORSSD_C_42 --plan
python reproduce.py EORSSD_C_42 --weights weights --data data
python verify_results.py --downloads weights
```

Use `EORSSD_I00_42` to switch off both forms of correction on the frozen EORSSD C model, `noise-46-R0` to vary inference noise, or `transfer-ORSI-4199-C` to test the ORSI-4199 model on EORSSD.

### Train from the backbone initialization

For training, prepare the official training images and PNG masks with matching stems in `Imgs/` and `GT/`. Place the original ImageNet PVT-v2-B4-M initialization in `weights/`. The [protocol](docs/reproduction.md) links the data and initialization sources and explains the ablations.

```bash
CUDA_VISIBLE_DEVICES=0 python train.py --dataset EORSSD --variant C --seed 42 \
  --train data/EORSSD/train --pvt weights/pvt_v2_b4_m.pth --out runs/EORSSD_C_42
```

## Scope and attribution

This repository contains the CoReSal implementation, experimental measurements, analysis plots and links to model-only weights and predictions. Raw imagery, annotations, third-party model code and third-party checkpoints remain with their providers. The [comparison data](results/comparison) distinguish literature values from our own measurements.

CoReSal uses [IPDiff](https://doi.org/10.1007/s11263-026-02931-y) components, a PVT-v2 backbone and the metric conventions of [MatlabEvaluationTools](https://github.com/MathLee/MatlabEvaluationTools). Please acknowledge the original works and dataset providers when using their materials.

**Repository for citation** · https://github.com/zguo5284-svg/CoReSal
