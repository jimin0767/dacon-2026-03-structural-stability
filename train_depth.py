#!/usr/bin/env python3
"""
===============================================================================
Depth Model Training Only
===============================================================================
Stripped-down version of the training part from depth_blend.py.

What it keeps exactly from depth_blend.py:
  - MultiViewNet architecture
  - DepthDataset loading front_depth.png / top_depth.png
  - Same train / val transforms
  - Same optimizer, scheduler, loss, AMP, grad accumulation
  - Same seeds: 42, 142, 242
  - Same final-training logic: train + dev_aug for training, dev for reporting only

What it removes:
  - RGB inference / blending
  - TTA inference
  - Submission generation
  - Any non-training phase logic

Usage:
  py -3.12 depth_train_only.py
  py -3.12 depth_train_only.py --data-dir .\open --output-dir .\checkpoints_depth
  py -3.12 depth_train_only.py --force
===============================================================================
"""

import os
import math
import random
import argparse
import warnings

import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, ConcatDataset
import torchvision.transforms as TV
import timm

try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    HAS_ALBUM = True
except ImportError:
    HAS_ALBUM = False

warnings.filterwarnings("ignore")


# ============================================================================
# DEFAULT CONFIG — kept aligned with depth_blend.py
# ============================================================================
DATA_DIR = "./open"
DEPTH_CKPT_DIR = "./checkpoints_depth"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BACKBONE = "convnext_small.fb_in22k_ft_in1k_384"
IMG_SIZE = 384
BATCH_SIZE = 4
ACCUM_STEPS = 8
LR = 2e-4
MIN_LR = 1e-6
WEIGHT_DECAY = 1e-2
WARMUP_EPOCHS = 2
LABEL_SMOOTHING = 0.05
FINAL_EPOCHS = 30
NUM_WORKERS = 0
USE_AMP = True

DEPTH_SEEDS = [42, 142, 242]


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================================
# MODEL — same as depth_blend.py
# ============================================================================
class MultiViewNet(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        self.backbone = timm.create_model(BACKBONE, pretrained=pretrained, num_classes=0)
        d = self.backbone.num_features
        self.front_proj = nn.Sequential(nn.Linear(d, d), nn.GELU())
        self.top_proj = nn.Sequential(nn.Linear(d, d), nn.GELU())
        self.cross_attn = nn.MultiheadAttention(embed_dim=d, num_heads=8, batch_first=True, dropout=0.1)
        self.attn_norm = nn.LayerNorm(d)
        self.head = nn.Sequential(
            nn.Linear(d * 2, 512), nn.BatchNorm1d(512), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(256, 1),
        )

    def forward(self, views):
        f1 = self.front_proj(self.backbone(views[0]))
        f2 = self.top_proj(self.backbone(views[1]))
        seq = torch.stack([f1, f2], dim=1)
        attn_out, _ = self.cross_attn(seq, seq, seq)
        attn_out = self.attn_norm(attn_out + seq)
        return self.head(attn_out.reshape(attn_out.size(0), -1)).squeeze(-1)


# ============================================================================
# DATASET — same as depth_blend.py
# ============================================================================
class DepthDataset(Dataset):
    """Loads front_depth.png and top_depth.png instead of front.png and top.png."""

    def __init__(self, df, root_dir, transform=None):
        self.df = df.reset_index(drop=True)
        self.root_dir = root_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def _load_depth(self, path: str):
        img = Image.open(path).convert("L")
        img_rgb = Image.merge("RGB", (img, img, img))
        return img_rgb

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        sid = row["id"]

        front_path = os.path.join(self.root_dir, sid, "front_depth.png")
        top_path = os.path.join(self.root_dir, sid, "top_depth.png")

        front_img = self._load_depth(front_path)
        top_img = self._load_depth(top_path)

        if self.transform and HAS_ALBUM and isinstance(self.transform, A.Compose):
            f_t = self.transform(image=np.array(front_img))["image"]
            t_t = self.transform(image=np.array(top_img))["image"]
        elif self.transform:
            f_t = self.transform(front_img)
            t_t = self.transform(top_img)
        else:
            tf = TV.Compose([TV.Resize((IMG_SIZE, IMG_SIZE)), TV.ToTensor()])
            f_t, t_t = tf(front_img), tf(top_img)

        label = 1.0 if row["label"] == "unstable" else 0.0
        return [f_t, t_t], torch.tensor(label, dtype=torch.float32)


# ============================================================================
# AUGMENTATION — same as depth_blend.py
# ============================================================================
def get_train_transform():
    if HAS_ALBUM:
        return A.Compose([
            A.Resize(IMG_SIZE, IMG_SIZE),
            A.OneOf([
                A.Perspective(scale=(0.02, 0.08), p=1.0),
                A.Affine(rotate=(-12, 12), translate_percent=(-0.08, 0.08), scale=(0.9, 1.1), p=1.0),
            ], p=0.7),
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5),
            A.GaussNoise(var_limit=(5, 20), p=0.3),
            A.OneOf([
                A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                A.MotionBlur(blur_limit=5, p=1.0),
            ], p=0.2),
            A.CoarseDropout(max_holes=4, max_height=25, max_width=25,
                            min_holes=1, min_height=10, min_width=10, p=0.2),
            A.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])
    return TV.Compose([
        TV.Resize((IMG_SIZE, IMG_SIZE)),
        TV.RandomHorizontalFlip(p=0.5),
        TV.RandomApply([TV.RandomPerspective(distortion_scale=0.1)], p=0.5),
        TV.ToTensor(),
        TV.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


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


# ============================================================================
# TRAINING UTILS — same as depth_blend.py
# ============================================================================
class SmoothBCELoss(nn.Module):
    def __init__(self, smoothing=0.05):
        super().__init__()
        self.smoothing = smoothing
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, targets):
        t = targets * (1.0 - self.smoothing) + 0.5 * self.smoothing
        return self.bce(logits, t)


class CosineWarmupScheduler:
    def __init__(self, optimizer, warmup, total, min_lr=1e-6):
        self.opt = optimizer
        self.warmup = warmup
        self.total = total
        self.min_lr = min_lr
        self.base_lrs = [pg["lr"] for pg in optimizer.param_groups]

    def step(self, epoch):
        if epoch < self.warmup:
            f = (epoch + 1) / self.warmup
        else:
            p = (epoch - self.warmup) / max(1, self.total - self.warmup)
            f = 0.5 * (1.0 + math.cos(math.pi * p))
        for pg, blr in zip(self.opt.param_groups, self.base_lrs):
            pg["lr"] = max(self.min_lr, blr * f)


def compute_logloss(labels, probs, eps=1e-15):
    probs = np.clip(probs, eps, 1 - eps)
    return float(-np.mean(labels * np.log(probs) + (1 - labels) * np.log(1 - probs)))


def train_one_epoch(model, loader, criterion, optimizer, scaler, epoch):
    model.train()
    total_loss, n = 0.0, 0
    optimizer.zero_grad()
    pbar = tqdm(loader, desc=f"  Epoch {epoch}", leave=False)
    for i, (views, labels) in enumerate(pbar):
        views = [v.to(DEVICE) for v in views]
        labels = labels.to(DEVICE)
        with torch.amp.autocast("cuda", enabled=USE_AMP):
            out = model(views)
            loss = criterion(out, labels) / ACCUM_STEPS
        scaler.scale(loss).backward()
        if (i + 1) % ACCUM_STEPS == 0 or (i + 1) == len(loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
        total_loss += loss.item() * ACCUM_STEPS
        n += 1
        pbar.set_postfix(loss=f"{total_loss / n:.4f}")
    return total_loss / n


@torch.no_grad()
def get_probs(model, loader):
    model.eval()
    ps = []
    for views, _ in loader:
        views = [v.to(DEVICE) for v in views]
        with torch.amp.autocast("cuda", enabled=USE_AMP):
            out = model(views)
        ps.extend(torch.sigmoid(out).cpu().numpy())
    return np.array(ps)


# ============================================================================
# TRAIN ONLY
# ============================================================================
def train_depth_models(data_dir: str, output_dir: str, seeds, force: bool = False):
    print(f"\n{'=' * 60}")
    print("TRAINING DEPTH-ONLY MODELS")
    print(f"{'=' * 60}")
    print(f"Device: {DEVICE}")
    print(f"Backbone: {BACKBONE}")
    print(f"Seeds: {seeds}")
    print("Input: front_depth.png + top_depth.png (grayscale → 3ch)")

    train_df = pd.read_csv(os.path.join(data_dir, "train.csv"))
    dev_df = pd.read_csv(os.path.join(data_dir, "dev.csv"))
    dev_labels = np.array([1.0 if l == "unstable" else 0.0 for l in dev_df["label"]], dtype=np.float64)

    os.makedirs(output_dir, exist_ok=True)

    dev_val_ds = DepthDataset(dev_df, os.path.join(data_dir, "dev"), get_val_transform())
    dev_val_loader = DataLoader(
        dev_val_ds,
        batch_size=BATCH_SIZE * 2,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    for seed in seeds:
        save_path = os.path.join(output_dir, f"depth_seed{seed}.pth")
        if os.path.exists(save_path) and not force:
            print(f"\n--- Seed {seed} exists, skipping ---")
            continue

        print(f"\n{'=' * 60}")
        print(f"Depth Seed {seed}")
        print(f"{'=' * 60}")
        seed_everything(seed)

        train_ds = DepthDataset(train_df, os.path.join(data_dir, "train"), get_train_transform())
        dev_ds = DepthDataset(dev_df, os.path.join(data_dir, "dev"), get_train_transform())
        combined = ConcatDataset([train_ds, dev_ds])
        train_loader = DataLoader(
            combined,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=NUM_WORKERS,
            pin_memory=True,
            drop_last=True,
        )

        model = MultiViewNet(pretrained=True).to(DEVICE)
        criterion = SmoothBCELoss(LABEL_SMOOTHING)
        optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        scheduler = CosineWarmupScheduler(optimizer, WARMUP_EPOCHS, FINAL_EPOCHS, MIN_LR)
        scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)

        for epoch in range(1, FINAL_EPOCHS + 1):
            scheduler.step(epoch - 1)
            loss = train_one_epoch(model, train_loader, criterion, optimizer, scaler, epoch)
            if epoch % 5 == 0 or epoch == FINAL_EPOCHS:
                probs = get_probs(model, dev_val_loader)
                ll = compute_logloss(dev_labels, probs)
                acc = float(np.mean((probs > 0.5) == dev_labels))
                print(f"  Epoch {epoch:2d} | Loss: {loss:.4f} | Dev LL: {ll:.4f} Acc: {acc:.3f}")
            else:
                print(f"  Epoch {epoch:2d} | Loss: {loss:.4f}")

        torch.save(model.state_dict(), save_path)
        probs = get_probs(model, dev_val_loader)
        ll = compute_logloss(dev_labels, probs)
        acc = float(np.mean((probs > 0.5) == dev_labels))
        print(f"  ✅ Saved: {save_path} (Dev LL={ll:.4f} Acc={acc:.3f})")

        del model, optimizer, scaler, train_loader
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ============================================================================
# CLI
# ============================================================================
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=DATA_DIR)
    parser.add_argument("--output-dir", default=DEPTH_CKPT_DIR)
    parser.add_argument("--force", action="store_true", help="Overwrite existing depth checkpoints")
    parser.add_argument("--seeds", type=int, nargs="*", default=DEPTH_SEEDS,
                        help="Depth seeds to train (default: 42 142 242)")
    return parser.parse_args()


def main():
    args = parse_args()
    train_depth_models(args.data_dir, args.output_dir, args.seeds, force=args.force)


if __name__ == "__main__":
    main()
