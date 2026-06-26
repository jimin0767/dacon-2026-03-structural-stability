# 구조물 안정성 물리 추론 AI 경진대회 — Structural Stability Physics-Reasoning AI

Multi-view computer-vision solution for the **월간 데이콘 (Monthly Dacon, 2026-03)**
structural-stability competition: predict whether a 3D block structure is stable or
unstable from rendered front/top images, scored by LogLoss.

> **Result: 🥇 Public 1st / Private 4th.** Calibrated dev-set LogLoss ≈ 0.0084.

## Approach

- **Backbone:** ConvNeXt-Small (ImageNet-22k, 384×384), run on both the front and top
  views and fused with **cross-attention**.
- **Three modality branches** (3 seeds each):
  1. **RGB** — original front/top renders
  2. **Depth** — monocular depth maps from Depth-Anything-V2-Small
  3. **Video-RGB** — frames extracted from each sample's `simulation.mp4` (5–10× more data)
- **Ensemble:** seed-wise weighted averaging in logit space → RGB + Video fused into a
  "color" branch → **disagreement-aware dynamic blending** of color vs depth (50/50 when
  they agree, shifting up to 93:7 toward the more confident branch when they disagree) →
  temperature scaling (T = 0.2). All hyperparameters Optuna-tuned (`real_final_meta.json`).

## Environment

- Python 3.12+, CUDA GPU (tested on RTX 3060; ~8–10 h for a full reproduction)

```bash
pip install -r requirements.txt
```

## Data & weights (not included)

- **Competition data** (~1 GB) is **not committed** — download `open.zip` from the Dacon
  competition page and unzip it so that
  `./open/{train,dev,test,train.csv,dev.csv,sample_submission.csv}` exist.
- **Pretrained weights** are **not committed** (9 checkpoints, ~206 MB each). Retrain them
  with `reproduce.py` (below). `create_depth.py` downloads Depth-Anything-V2-Small from
  HuggingFace at runtime and writes depth PNGs in-place into the data folders.

## Reproduce

```bash
# Full pipeline (~8–10 h on one GPU)
python reproduce.py --all

# Or step by step
python reproduce.py --step depth-maps    # Step 1: depth maps (~30 min)
python reproduce.py --step train-rgb     # Step 2: RGB branch   (seeds 142/242/342)
python reproduce.py --step train-depth   # Step 3: Depth branch (seeds 42/142/242)
python reproduce.py --step train-video   # Step 4: Video-RGB branch (seeds 142/242/342)
python reproduce.py --step inference     # Step 5: ensemble → ./submission/real_final_reproduced.csv
```

If you already have the 9 checkpoints, place them in `./checkpoints`, `./checkpoints_depth`,
and `./checkpoints_video`, then run `python reproduce.py --step inference`.

## Training details

- Loss: Smooth BCE (label smoothing 0.05) · Optimizer: AdamW (lr 2e-4, wd 1e-2)
- Scheduler: cosine warmup (2 warmup / 30 total epochs) · final training on train + dev
- Augmentation: Perspective, Affine, HorizontalFlip, BrightnessContrast, GaussNoise, Blur, CoarseDropout

## Stack
`Python` · `PyTorch` · `timm (ConvNeXt-Small)` · `Depth-Anything-V2` · `albumentations` · `OpenCV` · `Optuna`
