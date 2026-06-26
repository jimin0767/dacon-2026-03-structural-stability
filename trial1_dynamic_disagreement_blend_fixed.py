#!/usr/bin/env python3
"""
Trial 1 — Disagreement-aware dynamic RGB/Depth blend (fixed)

Fixes vs the previous version
-----------------------------
1. Correctly handles both batch formats:
     - dev/val:  ([front_batch, top_batch], labels)
     - test:     [front_batch, top_batch]
2. Adds explicit finite-value checks so NaN/Inf predictions fail early.
3. Uses shape-safe log-loss and probability transforms.
4. Keeps the intended Trial 1 logic unchanged:
     - base rule: 50/50
     - if RGB/Depth disagree enough and one branch is clearly more confident,
       shift to 60/40 toward the stronger modality
     - blend in logit space
     - apply final T=0.40

Usage
-----
py -3.12 .\\trial1_dynamic_disagreement_blend_fixed.py \
  --data-dir .\\open \
  --rgb-ckpt-dir .\\checkpoints \
  --depth-ckpt-dir .\\checkpoints_depth \
  --out-dir .\\submission \
  --tta-count 5
"""

from __future__ import annotations

import argparse
import os
import random
import warnings
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as TV
import timm

try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    HAS_ALBUM = True
except ImportError:
    HAS_ALBUM = False

warnings.filterwarnings("ignore")


# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------
BACKBONE = "convnext_small.fb_in22k_ft_in1k_384"
IMG_SIZE = 384
BATCH_SIZE = 8
NUM_WORKERS = 0
USE_AMP = True
EPS = 1e-7

RGB_CHECKPOINTS = [
    "final_seed142.pth",
    "final_seed242.pth",
    "final_seed342.pth",
]
DEPTH_CHECKPOINTS = [
    "depth_seed42.pth",
    "depth_seed142.pth",
    "depth_seed242.pth",
]


# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def log(msg: str = "") -> None:
    print(msg, flush=True)


def ensure_paths_exist(paths: Sequence[str], description: str) -> None:
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        joined = "\n  - ".join([""] + missing)
        raise FileNotFoundError(f"Missing {description}:{joined}")


def load_state_dict_compat(path: str, device: str) -> dict:
    try:
        state = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(path, map_location=device)

    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]

    clean_state = {}
    for k, v in state.items():
        nk = k[7:] if k.startswith("module.") else k
        clean_state[nk] = v
    return clean_state


def as_float_1d(x: np.ndarray | Sequence[float], name: str) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D after reshape, got shape={arr.shape}")
    return arr


def check_finite(name: str, x: np.ndarray) -> None:
    arr = np.asarray(x)
    if not np.isfinite(arr).all():
        bad = np.size(arr) - np.isfinite(arr).sum()
        raise ValueError(f"{name} contains {bad} non-finite values (NaN or Inf).")


def clip_probs(x: np.ndarray) -> np.ndarray:
    arr = as_float_1d(x, "probabilities")
    arr = np.clip(arr, EPS, 1.0 - EPS)
    check_finite("clipped probabilities", arr)
    return arr


def prob_to_logit(p: np.ndarray) -> np.ndarray:
    p = clip_probs(p)
    logits = np.log(p) - np.log1p(-p)
    check_finite("logits", logits)
    return logits


def logit_to_prob(x: np.ndarray) -> np.ndarray:
    x = as_float_1d(x, "logits")
    x = np.clip(x, -50.0, 50.0)
    probs = 1.0 / (1.0 + np.exp(-x))
    probs = clip_probs(probs)
    return probs


def apply_temperature_from_probs(probs: np.ndarray, temperature: float) -> np.ndarray:
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    logits = prob_to_logit(probs)
    scaled = logit_to_prob(logits / float(temperature))
    return scaled


def compute_logloss(labels: np.ndarray, probs: np.ndarray) -> float:
    y = as_float_1d(labels, "labels")
    p = clip_probs(probs)
    if len(y) != len(p):
        raise ValueError(f"labels/probs length mismatch: {len(y)} vs {len(p)}")
    if not np.all((y == 0.0) | (y == 1.0)):
        raise ValueError("labels must be binary 0/1 for log-loss")
    loss = -np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
    if not np.isfinite(loss):
        raise ValueError("computed logloss is not finite")
    return float(loss)


def save_submission(ids: Sequence[str], probs: np.ndarray, path: str) -> None:
    probs = clip_probs(probs)
    if len(ids) != len(probs):
        raise ValueError(f"id/prob length mismatch: {len(ids)} vs {len(probs)}")
    pd.DataFrame({
        "id": list(ids),
        "unstable_prob": probs,
        "stable_prob": 1.0 - probs,
    }).to_csv(path, index=False, encoding="utf-8-sig")


# -----------------------------------------------------------------------------
# Model
# -----------------------------------------------------------------------------
class MultiViewNet(nn.Module):
    def __init__(self, pretrained: bool = False):
        super().__init__()
        self.backbone = timm.create_model(BACKBONE, pretrained=pretrained, num_classes=0)
        d = self.backbone.num_features
        self.front_proj = nn.Sequential(nn.Linear(d, d), nn.GELU())
        self.top_proj = nn.Sequential(nn.Linear(d, d), nn.GELU())
        self.cross_attn = nn.MultiheadAttention(embed_dim=d, num_heads=8, batch_first=True, dropout=0.1)
        self.attn_norm = nn.LayerNorm(d)
        self.head = nn.Sequential(
            nn.Linear(d * 2, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, 1),
        )

    def forward(self, views: Sequence[torch.Tensor]) -> torch.Tensor:
        if len(views) != 2:
            raise ValueError(f"MultiViewNet expects 2 views, got {len(views)}")
        if views[0].dim() != 4 or views[1].dim() != 4:
            raise ValueError(
                f"Each view must be 4D [B,C,H,W], got {tuple(views[0].shape)} and {tuple(views[1].shape)}"
            )

        f1 = self.front_proj(self.backbone(views[0]))
        f2 = self.top_proj(self.backbone(views[1]))
        seq = torch.stack([f1, f2], dim=1)
        attn_out, _ = self.cross_attn(seq, seq, seq)
        attn_out = self.attn_norm(attn_out + seq)
        logits = self.head(attn_out.reshape(attn_out.size(0), -1)).squeeze(-1)
        return logits


# -----------------------------------------------------------------------------
# Dataset
# -----------------------------------------------------------------------------
class TwoViewDataset(Dataset):
    def __init__(self, df: pd.DataFrame, root_dir: str, image_kind: str, transform=None, is_test: bool = False):
        self.df = df.reset_index(drop=True)
        self.root_dir = root_dir
        self.image_kind = image_kind
        self.transform = transform
        self.is_test = is_test

        if image_kind not in {"rgb", "depth"}:
            raise ValueError(f"Unsupported image_kind: {image_kind}")

    def __len__(self) -> int:
        return len(self.df)

    def _load_rgb(self, path: str) -> Image.Image:
        return Image.open(path).convert("RGB")

    def _load_depth_rgb(self, path: str) -> Image.Image:
        img = Image.open(path).convert("L")
        return Image.merge("RGB", (img, img, img))

    def _load_pair(self, sample_id: str) -> Tuple[Image.Image, Image.Image]:
        if self.image_kind == "rgb":
            front_name, top_name = "front.png", "top.png"
            loader = self._load_rgb
        else:
            front_name, top_name = "front_depth.png", "top_depth.png"
            loader = self._load_depth_rgb

        front = loader(os.path.join(self.root_dir, sample_id, front_name))
        top = loader(os.path.join(self.root_dir, sample_id, top_name))
        return front, top

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        sample_id = row["id"]
        front_img, top_img = self._load_pair(sample_id)

        if self.transform is not None and HAS_ALBUM and isinstance(self.transform, A.Compose):
            front_tensor = self.transform(image=np.array(front_img))["image"]
            top_tensor = self.transform(image=np.array(top_img))["image"]
        elif self.transform is not None:
            front_tensor = self.transform(front_img)
            top_tensor = self.transform(top_img)
        else:
            tf = TV.Compose([TV.Resize((IMG_SIZE, IMG_SIZE)), TV.ToTensor()])
            front_tensor = tf(front_img)
            top_tensor = tf(top_img)

        if self.is_test:
            return [front_tensor, top_tensor]

        label = 1.0 if row["label"] == "unstable" else 0.0
        return [front_tensor, top_tensor], torch.tensor(label, dtype=torch.float32)


# -----------------------------------------------------------------------------
# Transforms
# -----------------------------------------------------------------------------
def get_val_transform():
    if HAS_ALBUM:
        return A.Compose([
            A.Resize(IMG_SIZE, IMG_SIZE),
            A.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])
    return TV.Compose([
        TV.Resize((IMG_SIZE, IMG_SIZE)),
        TV.ToTensor(),
        TV.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def get_rgb_tta_transform():
    if HAS_ALBUM:
        return A.Compose([
            A.Resize(IMG_SIZE, IMG_SIZE),
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.7),
            A.Perspective(scale=(0.01, 0.04), p=0.3),
            A.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])
    return TV.Compose([
        TV.Resize((IMG_SIZE, IMG_SIZE)),
        TV.RandomHorizontalFlip(p=0.5),
        TV.ToTensor(),
        TV.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def get_depth_tta_transform():
    if HAS_ALBUM:
        return A.Compose([
            A.Resize(IMG_SIZE, IMG_SIZE),
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.10, contrast_limit=0.10, p=0.5),
            A.Perspective(scale=(0.01, 0.04), p=0.3),
            A.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])
    return TV.Compose([
        TV.Resize((IMG_SIZE, IMG_SIZE)),
        TV.RandomHorizontalFlip(p=0.5),
        TV.ToTensor(),
        TV.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


# -----------------------------------------------------------------------------
# Inference
# -----------------------------------------------------------------------------
def build_loader(df: pd.DataFrame, split_root: str, image_kind: str, transform, is_test: bool) -> DataLoader:
    ds = TwoViewDataset(df=df, root_dir=split_root, image_kind=image_kind, transform=transform, is_test=is_test)
    return DataLoader(
        ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )


def unpack_views_from_batch(batch) -> List[torch.Tensor]:
    # dev/val: ([front_batch, top_batch], labels)
    if isinstance(batch, (list, tuple)) and len(batch) == 2 and isinstance(batch[0], (list, tuple)):
        views = batch[0]
        if len(views) != 2 or not all(torch.is_tensor(v) for v in views):
            raise TypeError(f"Unexpected dev/val batch structure: {type(batch)}")
        return [views[0], views[1]]

    # test: [front_batch, top_batch]
    if isinstance(batch, (list, tuple)) and len(batch) == 2 and all(torch.is_tensor(x) for x in batch):
        if batch[0].dim() == 4 and batch[1].dim() == 4:
            return [batch[0], batch[1]]

    raise TypeError(
        "Unexpected batch structure. Expected ([front_batch, top_batch], labels) or [front_batch, top_batch]."
    )


@torch.no_grad()
def predict_probs(model: nn.Module, loader: DataLoader, device: str) -> np.ndarray:
    model.eval()
    outputs: List[np.ndarray] = []

    autocast_enabled = USE_AMP and device.startswith("cuda")
    autocast_device = "cuda" if device.startswith("cuda") else "cpu"

    for batch in loader:
        views = unpack_views_from_batch(batch)
        views = [v.to(device, non_blocking=True) for v in views]

        with torch.amp.autocast(autocast_device, enabled=autocast_enabled):
            logits = model(views)

        probs = torch.sigmoid(logits).detach().cpu().numpy().reshape(-1)
        outputs.append(probs)

    if not outputs:
        raise ValueError("No predictions were produced.")

    pred = np.concatenate(outputs, axis=0).astype(np.float64)
    pred = clip_probs(pred)
    return pred


def ensemble_predict(
    checkpoint_paths: Sequence[str],
    df: pd.DataFrame,
    split_root: str,
    image_kind: str,
    device: str,
    tta_count: int,
    split_name: str,
) -> np.ndarray:
    preds: List[np.ndarray] = []

    if image_kind == "rgb":
        tta_transform = get_rgb_tta_transform()
    else:
        tta_transform = get_depth_tta_transform()

    base_loader = build_loader(df, split_root, image_kind, get_val_transform(), is_test=(split_name == "test"))

    for ckpt_path in tqdm(checkpoint_paths, desc=f"{image_kind.upper()} {split_name}"):
        model = MultiViewNet(pretrained=False).to(device)
        state_dict = load_state_dict_compat(ckpt_path, device)
        model.load_state_dict(state_dict, strict=True)

        ckpt_preds = [predict_probs(model, base_loader, device)]

        for _ in range(tta_count):
            tta_loader = build_loader(df, split_root, image_kind, tta_transform, is_test=(split_name == "test"))
            ckpt_preds.append(predict_probs(model, tta_loader, device))

        ckpt_preds = np.stack(ckpt_preds, axis=0)
        ckpt_mean = np.mean(ckpt_preds, axis=0)
        ckpt_mean = clip_probs(ckpt_mean)
        preds.append(ckpt_mean)

        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    stacked = np.stack(preds, axis=0)
    final_pred = np.mean(stacked, axis=0)
    final_pred = clip_probs(final_pred)
    return final_pred


# -----------------------------------------------------------------------------
# Dynamic blending
# -----------------------------------------------------------------------------
@dataclass
class BlendRule:
    disagreement_threshold: float = 0.15
    confidence_margin: float = 0.08
    stronger_weight: float = 0.60
    weaker_weight: float = 0.40
    default_rgb_weight: float = 0.50
    default_depth_weight: float = 0.50
    final_temperature: float = 0.40


@dataclass
class BlendResult:
    raw_probs: np.ndarray
    final_probs: np.ndarray
    rgb_weights: np.ndarray
    depth_weights: np.ndarray
    disagreement: np.ndarray
    rgb_confidence: np.ndarray
    depth_confidence: np.ndarray
    shifted_to_rgb: np.ndarray
    shifted_to_depth: np.ndarray
    stayed_default: np.ndarray


def dynamic_logit_blend(rgb_probs: np.ndarray, depth_probs: np.ndarray, rule: BlendRule) -> BlendResult:
    rgb_probs = clip_probs(rgb_probs)
    depth_probs = clip_probs(depth_probs)
    if len(rgb_probs) != len(depth_probs):
        raise ValueError(f"rgb/depth length mismatch: {len(rgb_probs)} vs {len(depth_probs)}")

    disagreement = np.abs(rgb_probs - depth_probs)
    rgb_conf = np.abs(rgb_probs - 0.5)
    depth_conf = np.abs(depth_probs - 0.5)

    rgb_w = np.full_like(rgb_probs, rule.default_rgb_weight, dtype=np.float64)
    depth_w = np.full_like(depth_probs, rule.default_depth_weight, dtype=np.float64)

    strong_disagree = disagreement >= rule.disagreement_threshold
    rgb_stronger = strong_disagree & (rgb_conf >= depth_conf + rule.confidence_margin)
    depth_stronger = strong_disagree & (depth_conf >= rgb_conf + rule.confidence_margin)

    rgb_w[rgb_stronger] = rule.stronger_weight
    depth_w[rgb_stronger] = rule.weaker_weight

    rgb_w[depth_stronger] = rule.weaker_weight
    depth_w[depth_stronger] = rule.stronger_weight

    rgb_logits = prob_to_logit(rgb_probs)
    depth_logits = prob_to_logit(depth_probs)
    blend_logits = rgb_w * rgb_logits + depth_w * depth_logits
    raw_probs = logit_to_prob(blend_logits)
    final_probs = apply_temperature_from_probs(raw_probs, rule.final_temperature)

    stayed_default = ~(rgb_stronger | depth_stronger)
    return BlendResult(
        raw_probs=raw_probs,
        final_probs=final_probs,
        rgb_weights=rgb_w,
        depth_weights=depth_w,
        disagreement=disagreement,
        rgb_confidence=rgb_conf,
        depth_confidence=depth_conf,
        shifted_to_rgb=rgb_stronger,
        shifted_to_depth=depth_stronger,
        stayed_default=stayed_default,
    )


def build_diagnostics(ids: Sequence[str], rgb_probs: np.ndarray, depth_probs: np.ndarray, result: BlendResult) -> pd.DataFrame:
    action = np.where(
        result.shifted_to_rgb,
        "shift_to_rgb_60_40",
        np.where(result.shifted_to_depth, "shift_to_depth_40_60", "keep_50_50"),
    )
    df = pd.DataFrame({
        "id": list(ids),
        "rgb_prob": clip_probs(rgb_probs),
        "depth_prob": clip_probs(depth_probs),
        "abs_diff": as_float_1d(result.disagreement, "disagreement"),
        "rgb_conf": as_float_1d(result.rgb_confidence, "rgb_confidence"),
        "depth_conf": as_float_1d(result.depth_confidence, "depth_confidence"),
        "rgb_weight": as_float_1d(result.rgb_weights, "rgb_weights"),
        "depth_weight": as_float_1d(result.depth_weights, "depth_weights"),
        "blend_raw": clip_probs(result.raw_probs),
        "blend_T040": clip_probs(result.final_probs),
        "action": action,
    })
    return df.sort_values(["abs_diff", "rgb_conf", "depth_conf"], ascending=[False, False, False]).reset_index(drop=True)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Trial 1 — Disagreement-aware dynamic RGB/Depth blend (fixed)")
    parser.add_argument("--data-dir", type=str, default="./open")
    parser.add_argument("--rgb-ckpt-dir", type=str, default="./checkpoints")
    parser.add_argument("--depth-ckpt-dir", type=str, default="./checkpoints_depth")
    parser.add_argument("--out-dir", type=str, default="./submission")
    parser.add_argument("--tta-count", type=int, default=15, help="Per-model TTA repetitions")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--device", type=str, default=("cuda" if torch.cuda.is_available() else "cpu"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--disagreement-threshold", type=float, default=0.15)
    parser.add_argument("--confidence-margin", type=float, default=0.08)
    parser.add_argument("--stronger-weight", type=float, default=0.60)
    parser.add_argument("--temperature", type=float, default=0.40)
    return parser.parse_args()


def main() -> None:
    global BATCH_SIZE

    args = parse_args()
    BATCH_SIZE = args.batch_size

    seed_everything(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available.")

    rgb_ckpts = [os.path.join(args.rgb_ckpt_dir, name) for name in RGB_CHECKPOINTS]
    depth_ckpts = [os.path.join(args.depth_ckpt_dir, name) for name in DEPTH_CHECKPOINTS]
    ensure_paths_exist(rgb_ckpts, "RGB checkpoints")
    ensure_paths_exist(depth_ckpts, "Depth checkpoints")

    sample_sub_path = os.path.join(args.data_dir, "sample_submission.csv")
    dev_csv_path = os.path.join(args.data_dir, "dev.csv")
    test_root = os.path.join(args.data_dir, "test")
    dev_root = os.path.join(args.data_dir, "dev")

    ensure_paths_exist([sample_sub_path, dev_csv_path], "required CSV files")
    ensure_paths_exist([test_root, dev_root], "required data folders")

    test_df = pd.read_csv(sample_sub_path)
    dev_df = pd.read_csv(dev_csv_path)
    test_ids = test_df["id"].tolist()
    dev_ids = dev_df["id"].tolist()
    dev_labels = (dev_df["label"].values == "unstable").astype(np.float64)

    rule = BlendRule(
        disagreement_threshold=args.disagreement_threshold,
        confidence_margin=args.confidence_margin,
        stronger_weight=args.stronger_weight,
        weaker_weight=1.0 - args.stronger_weight,
        default_rgb_weight=0.50,
        default_depth_weight=0.50,
        final_temperature=args.temperature,
    )

    log("=" * 80)
    log("TRIAL 1 — DISAGREEMENT-AWARE DYNAMIC RGB/DEPTH BLEND (FIXED)")
    log("=" * 80)
    log(f"Device              : {device}")
    log(f"Data dir            : {args.data_dir}")
    log(f"RGB ckpt dir        : {args.rgb_ckpt_dir}")
    log(f"Depth ckpt dir      : {args.depth_ckpt_dir}")
    log(f"Out dir             : {args.out_dir}")
    log(f"TTA count           : {args.tta_count}")
    log(f"Disagreement thr    : {rule.disagreement_threshold:.2f}")
    log(f"Confidence margin   : {rule.confidence_margin:.2f}")
    log(f"Stronger weight     : {rule.stronger_weight:.2f}")
    log(f"Final temperature   : {rule.final_temperature:.2f}")
    log("")

    log("RGB checkpoints:")
    for p in rgb_ckpts:
        log(f"  - {p}")
    log("Depth checkpoints:")
    for p in depth_ckpts:
        log(f"  - {p}")
    log("")

    # Dev predictions (local sanity)
    log("[1/4] Running DEV inference...")
    rgb_dev = ensemble_predict(rgb_ckpts, dev_df, dev_root, "rgb", device, args.tta_count, split_name="dev")
    depth_dev = ensemble_predict(depth_ckpts, dev_df, dev_root, "depth", device, args.tta_count, split_name="dev")

    base50_dev_raw = clip_probs(0.5 * rgb_dev + 0.5 * depth_dev)
    base50_dev_t = apply_temperature_from_probs(base50_dev_raw, rule.final_temperature)
    trial1_dev = dynamic_logit_blend(rgb_dev, depth_dev, rule)

    log(f"  RGB dev logloss                : {compute_logloss(dev_labels, rgb_dev):.6f}")
    log(f"  Depth dev logloss              : {compute_logloss(dev_labels, depth_dev):.6f}")
    log(f"  Baseline 50/50 + T{rule.final_temperature:.2f}  : {compute_logloss(dev_labels, base50_dev_t):.6f}")
    log(f"  Trial1 dynamic + T{rule.final_temperature:.2f} : {compute_logloss(dev_labels, trial1_dev.final_probs):.6f}")
    log("")

    # Test predictions
    log("[2/4] Running TEST inference...")
    rgb_test = ensemble_predict(rgb_ckpts, test_df, test_root, "rgb", device, args.tta_count, split_name="test")
    depth_test = ensemble_predict(depth_ckpts, test_df, test_root, "depth", device, args.tta_count, split_name="test")

    # Build outputs
    log("[3/4] Building baseline + dynamic blend outputs...")
    base50_test_raw = clip_probs(0.5 * rgb_test + 0.5 * depth_test)
    base50_test_t = apply_temperature_from_probs(base50_test_raw, rule.final_temperature)
    trial1_test = dynamic_logit_blend(rgb_test, depth_test, rule)

    shifted_to_rgb = int(trial1_test.shifted_to_rgb.sum())
    shifted_to_depth = int(trial1_test.shifted_to_depth.sum())
    stayed_default = int(trial1_test.stayed_default.sum())
    log(f"  Keep 50/50       : {stayed_default}")
    log(f"  Shift to RGB     : {shifted_to_rgb}")
    log(f"  Shift to Depth   : {shifted_to_depth}")
    log(f"  Mean |RGB-Depth| : {trial1_test.disagreement.mean():.6f}")
    log(f"  Count |diff|>=thr: {int((trial1_test.disagreement >= rule.disagreement_threshold).sum())}")
    log("")

    # Save artifacts
    log("[4/4] Saving CSV files...")
    rgb_raw_path = os.path.join(args.out_dir, "trial1_rgb_raw.csv")
    depth_raw_path = os.path.join(args.out_dir, "trial1_depth_raw.csv")
    base50_path = os.path.join(args.out_dir, f"trial1_baseline_blend50_T{rule.final_temperature:.2f}.csv")
    final_path = os.path.join(args.out_dir, f"trial1_dynamic_disagreement_T{rule.final_temperature:.2f}.csv")
    diag_test_path = os.path.join(args.out_dir, "trial1_disagreement_diagnostics_test.csv")
    diag_dev_path = os.path.join(args.out_dir, "trial1_disagreement_diagnostics_dev.csv")

    save_submission(test_ids, rgb_test, rgb_raw_path)
    save_submission(test_ids, depth_test, depth_raw_path)
    save_submission(test_ids, base50_test_t, base50_path)
    save_submission(test_ids, trial1_test.final_probs, final_path)

    build_diagnostics(test_ids, rgb_test, depth_test, trial1_test).to_csv(diag_test_path, index=False, encoding="utf-8-sig")
    build_diagnostics(dev_ids, rgb_dev, depth_dev, trial1_dev).to_csv(diag_dev_path, index=False, encoding="utf-8-sig")

    log("Saved:")
    log(f"  - {rgb_raw_path}")
    log(f"  - {depth_raw_path}")
    log(f"  - {base50_path}")
    log(f"  - {final_path}")
    log(f"  - {diag_test_path}")
    log(f"  - {diag_dev_path}")
    log("")
    log("Recommended submission file:")
    log(f"  {final_path}")


if __name__ == "__main__":
    main()
