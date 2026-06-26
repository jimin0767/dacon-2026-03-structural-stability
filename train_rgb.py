
#!/usr/bin/env python3
"""
===============================================================================
Structural Stability Prediction — Final RGB Seeds Only
DACON: 구조물 안정성 물리 추론 AI 경진대회
===============================================================================

Purpose:
  Minimal script derived from train_stability.py that keeps the same core
  training recipe, but only trains the final RGB checkpoints:
    - final_seed142.pth
    - final_seed242.pth
    - final_seed342.pth

What is kept from train_stability.py:
  - Same ConvNeXt-Small backbone
  - Same MultiViewStabilityNet architecture
  - Same augmentation recipe
  - Same Smooth BCE loss with label smoothing
  - Same AdamW + cosine warmup schedule
  - Same train+dev combined final-training recipe
  - Same 30 final epochs
  - Same AMP / gradient accumulation logic

What is removed:
  - Quick test
  - 5-fold CV training
  - Calibration
  - Submission generation
  - Any phase other than final model training

Usage:
  py -3.12 train_stability_final_142_242_342.py
  py -3.12 train_stability_final_142_242_342.py --data-dir .\open --output-dir .\checkpoints
  py -3.12 train_stability_final_142_242_342.py --epochs 30 --batch-size 4 --seed 142
===============================================================================
"""

import os
import math
import random
import argparse
import warnings
from typing import List

import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, ConcatDataset
import torchvision.transforms as T
import timm

try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    HAS_ALBUM = True
except ImportError:
    HAS_ALBUM = False
    print("WARNING: albumentations not found. Using torchvision transforms only.")
    print("  Install for best results: pip install albumentations")

warnings.filterwarnings("ignore")


class CFG:
    # Data
    data_dir = "./open"
    output_dir = "./checkpoints"

    # Model
    backbone = "convnext_small.fb_in22k_ft_in1k_384"
    img_size = 384
    num_classes = 1

    # Training recipe (kept from train_stability.py)
    batch_size = 4
    accum_steps = 8
    lr = 2e-4
    min_lr = 1e-6
    weight_decay = 1e-2
    warmup_epochs = 2
    label_smoothing = 0.05
    final_epochs = 30

    # Seeds: 142, 242, 342
    seed = 142
    n_seeds = 3

    # Runtime
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = True
    num_workers = 2


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class StabilityDataset(Dataset):
    """Multi-view dataset: loads front.png + top.png per sample."""

    def __init__(self, df: pd.DataFrame, root_dir: str, transform=None):
        self.df = df.reset_index(drop=True)
        self.root_dir = root_dir
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        sample_id = row["id"]

        front_path = os.path.join(self.root_dir, sample_id, "front.png")
        top_path = os.path.join(self.root_dir, sample_id, "top.png")

        front_img = Image.open(front_path).convert("RGB")
        top_img = Image.open(top_path).convert("RGB")

        if self.transform:
            if HAS_ALBUM and isinstance(self.transform, A.Compose):
                front_tensor = self.transform(image=np.array(front_img))["image"]
                top_tensor = self.transform(image=np.array(top_img))["image"]
            else:
                front_tensor = self.transform(front_img)
                top_tensor = self.transform(top_img)
        else:
            to_t = T.ToTensor()
            front_tensor = to_t(front_img)
            top_tensor = to_t(top_img)

        label = 1.0 if row["label"] == "unstable" else 0.0
        return [front_tensor, top_tensor], torch.tensor(label, dtype=torch.float32)


def get_train_transform_album():
    return A.Compose([
        A.Resize(CFG.img_size, CFG.img_size),
        A.OneOf([
            A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=1.0),
            A.CLAHE(clip_limit=4.0, p=1.0),
            A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05, p=1.0),
        ], p=0.9),
        A.OneOf([
            A.Perspective(scale=(0.02, 0.08), p=1.0),
            A.Affine(rotate=(-12, 12), translate_percent=(-0.08, 0.08), scale=(0.9, 1.1), p=1.0),
        ], p=0.7),
        A.HorizontalFlip(p=0.5),
        A.OneOf([
            A.GaussianBlur(blur_limit=(3, 5), p=1.0),
            A.MotionBlur(blur_limit=5, p=1.0),
        ], p=0.2),
        A.ToGray(p=0.15),
        A.GaussNoise(var_limit=(5, 25), p=0.2),
        A.CoarseDropout(
            max_holes=6, max_height=30, max_width=30,
            min_holes=1, min_height=10, min_width=10, p=0.3
        ),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


def get_train_transform_tv():
    return T.Compose([
        T.Resize((CFG.img_size, CFG.img_size)),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomApply([T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05)], p=0.8),
        T.RandomApply([T.RandomPerspective(distortion_scale=0.1)], p=0.5),
        T.RandomApply([T.RandomRotation(10)], p=0.5),
        T.RandomApply([T.GaussianBlur(kernel_size=5)], p=0.2),
        T.RandomGrayscale(p=0.15),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def get_val_transform():
    if HAS_ALBUM:
        return A.Compose([
            A.Resize(CFG.img_size, CFG.img_size),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])
    return T.Compose([
        T.Resize((CFG.img_size, CFG.img_size)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def get_train_transform():
    return get_train_transform_album() if HAS_ALBUM else get_train_transform_tv()


class MultiViewStabilityNet(nn.Module):
    def __init__(self, backbone_name=CFG.backbone, pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0)
        embed_dim = self.backbone.num_features

        self.front_proj = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.GELU())
        self.top_proj = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.GELU())

        self.cross_attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=8, batch_first=True, dropout=0.1)
        self.attn_norm = nn.LayerNorm(embed_dim)

        self.head = nn.Sequential(
            nn.Linear(embed_dim * 2, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, 1),
        )

    def forward(self, views):
        front, top = views[0], views[1]

        f_front = self.backbone(front)
        f_top = self.backbone(top)

        f_front = self.front_proj(f_front)
        f_top = self.top_proj(f_top)

        seq = torch.stack([f_front, f_top], dim=1)
        attn_out, _ = self.cross_attn(seq, seq, seq)
        attn_out = self.attn_norm(attn_out + seq)

        combined = attn_out.reshape(attn_out.size(0), -1)
        return self.head(combined).squeeze(-1)


class SmoothBCELoss(nn.Module):
    def __init__(self, smoothing=0.05):
        super().__init__()
        self.smoothing = smoothing
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, targets):
        targets_smooth = targets * (1.0 - self.smoothing) + 0.5 * self.smoothing
        return self.bce(logits, targets_smooth)


class CosineWarmupScheduler:
    def __init__(self, optimizer, warmup_epochs, total_epochs, min_lr=1e-6):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        self.base_lrs = [pg["lr"] for pg in optimizer.param_groups]

    def step(self, epoch):
        if epoch < self.warmup_epochs:
            factor = (epoch + 1) / self.warmup_epochs
        else:
            progress = (epoch - self.warmup_epochs) / max(1, self.total_epochs - self.warmup_epochs)
            factor = 0.5 * (1.0 + math.cos(math.pi * progress))

        for pg, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            pg["lr"] = max(self.min_lr, base_lr * factor)


def compute_logloss(labels, probs, eps=1e-15):
    probs = np.clip(probs, eps, 1 - eps)
    loss = -(labels * np.log(probs) + (1 - labels) * np.log(1 - probs))
    return float(np.mean(loss))


def train_one_epoch(model, loader, criterion, optimizer, scaler, epoch):
    model.train()
    total_loss = 0.0
    n_batches = 0

    optimizer.zero_grad()
    pbar = tqdm(loader, desc=f"Epoch {epoch} Train", leave=False)

    for i, (views, labels) in enumerate(pbar):
        views = [v.to(CFG.device, non_blocking=True) for v in views]
        labels = labels.to(CFG.device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=(CFG.use_amp and CFG.device.startswith("cuda"))):
            outputs = model(views)
            loss = criterion(outputs, labels) / CFG.accum_steps

        scaler.scale(loss).backward()

        if (i + 1) % CFG.accum_steps == 0 or (i + 1) == len(loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        total_loss += loss.item() * CFG.accum_steps
        n_batches += 1
        pbar.set_postfix(loss=f"{total_loss / max(n_batches, 1):.4f}")

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def validate(model, loader):
    model.eval()
    all_probs = []
    all_labels = []

    for views, labels in loader:
        views = [v.to(CFG.device, non_blocking=True) for v in views]
        with torch.amp.autocast("cuda", enabled=(CFG.use_amp and CFG.device.startswith("cuda"))):
            outputs = model(views)
        probs = torch.sigmoid(outputs).cpu().numpy()
        all_probs.extend(probs)
        all_labels.extend(labels.numpy())

    all_probs = np.array(all_probs, dtype=np.float64)
    all_labels = np.array(all_labels, dtype=np.float64)

    preds = (all_probs > 0.5).astype(int)
    acc = float(np.mean(preds == all_labels))
    logloss = compute_logloss(all_labels, all_probs)
    return logloss, acc


def get_target_seeds(base_seed: int, n_seeds: int) -> List[int]:
    return [base_seed + i * 100 for i in range(n_seeds)]


def train_final_models() -> None:
    print(f"\n{'='*68}")
    print("FINAL RGB TRAINING ONLY — SAME RECIPE AS train_stability.py")
    print(f"{'='*68}")
    print(f"Backbone            : {CFG.backbone}")
    print(f"Image size          : {CFG.img_size}")
    print(f"Final epochs        : {CFG.final_epochs}")
    print(f"Batch size          : {CFG.batch_size}")
    print(f"Accum steps         : {CFG.accum_steps}")
    print(f"Effective batch     : {CFG.batch_size * CFG.accum_steps}")
    print(f"Base seed           : {CFG.seed}")
    print(f"Target seeds        : {get_target_seeds(CFG.seed, CFG.n_seeds)}")
    print(f"Output dir          : {CFG.output_dir}")
    print(f"Device              : {CFG.device}")
    print(f"{'='*68}\n")

    train_csv = os.path.join(CFG.data_dir, "train.csv")
    dev_csv = os.path.join(CFG.data_dir, "dev.csv")
    if not os.path.exists(train_csv) or not os.path.exists(dev_csv):
        raise FileNotFoundError("train.csv or dev.csv not found under data_dir.")

    train_df = pd.read_csv(train_csv)
    dev_df = pd.read_csv(dev_csv)
    os.makedirs(CFG.output_dir, exist_ok=True)

    # dev monitor only
    dev_val_dataset = StabilityDataset(dev_df, os.path.join(CFG.data_dir, "dev"), get_val_transform())
    dev_val_loader = DataLoader(
        dev_val_dataset,
        batch_size=CFG.batch_size * 2,
        shuffle=False,
        num_workers=CFG.num_workers,
        pin_memory=CFG.device.startswith("cuda"),
    )

    for seed_idx in range(CFG.n_seeds):
        current_seed = CFG.seed + seed_idx * 100
        ckpt_path = os.path.join(CFG.output_dir, f"final_seed{current_seed}.pth")

        print(f"\n--- Training seed {current_seed} ({seed_idx + 1}/{CFG.n_seeds}) ---")
        seed_everything(current_seed)

        train_dataset = StabilityDataset(train_df, os.path.join(CFG.data_dir, "train"), get_train_transform())
        dev_aug_dataset = StabilityDataset(dev_df, os.path.join(CFG.data_dir, "dev"), get_train_transform())
        combined_dataset = ConcatDataset([train_dataset, dev_aug_dataset])

        train_loader = DataLoader(
            combined_dataset,
            batch_size=CFG.batch_size,
            shuffle=True,
            num_workers=CFG.num_workers,
            pin_memory=CFG.device.startswith("cuda"),
            drop_last=True,
        )

        model = MultiViewStabilityNet(pretrained=True).to(CFG.device)
        criterion = SmoothBCELoss(smoothing=CFG.label_smoothing)
        optimizer = optim.AdamW(model.parameters(), lr=CFG.lr, weight_decay=CFG.weight_decay)
        scheduler = CosineWarmupScheduler(optimizer, CFG.warmup_epochs, CFG.final_epochs, CFG.min_lr)
        scaler = torch.amp.GradScaler("cuda", enabled=(CFG.use_amp and CFG.device.startswith("cuda")))

        for epoch in range(1, CFG.final_epochs + 1):
            scheduler.step(epoch - 1)
            train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scaler, epoch)

            if epoch % 5 == 0 or epoch == CFG.final_epochs:
                dev_logloss, dev_acc = validate(model, dev_val_loader)
                print(
                    f"Epoch {epoch:2d} | Train Loss: {train_loss:.4f} | "
                    f"Dev LogLoss: {dev_logloss:.4f} Acc: {dev_acc:.3f}"
                )
            else:
                print(f"Epoch {epoch:2d} | Train Loss: {train_loss:.4f}")

        torch.save(model.state_dict(), ckpt_path)
        print(f"Saved: {ckpt_path}")

        del model, optimizer, scaler, train_loader, train_dataset, dev_aug_dataset, combined_dataset
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\n{'='*68}")
    print("DONE")
    print(f"{'='*68}")
    for seed in get_target_seeds(CFG.seed, CFG.n_seeds):
        print(f"  final_seed{seed}.pth")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train only final RGB models 142/242/342 using the train_stability.py recipe."
    )
    parser.add_argument("--data-dir", type=str, default=CFG.data_dir)
    parser.add_argument("--output-dir", type=str, default=CFG.output_dir)
    parser.add_argument("--backbone", type=str, default=CFG.backbone)
    parser.add_argument("--img-size", type=int, default=CFG.img_size)
    parser.add_argument("--epochs", type=int, default=CFG.final_epochs)
    parser.add_argument("--batch-size", type=int, default=CFG.batch_size)
    parser.add_argument("--seed", type=int, default=CFG.seed, help="Base seed. 142 => 142/242/342")
    parser.add_argument("--n-seeds", type=int, default=CFG.n_seeds)
    parser.add_argument("--num-workers", type=int, default=CFG.num_workers)
    return parser.parse_args()


def main():
    args = parse_args()

    CFG.data_dir = args.data_dir
    CFG.output_dir = args.output_dir
    CFG.backbone = args.backbone
    CFG.img_size = args.img_size
    CFG.final_epochs = args.epochs
    CFG.batch_size = args.batch_size
    CFG.seed = args.seed
    CFG.n_seeds = args.n_seeds
    CFG.num_workers = args.num_workers

    print(
        f"\n"
        f"╔══════════════════════════════════════════════════════════════════════╗\n"
        f"║  Final RGB Training Only                                            ║\n"
        f"║  DACON: 구조물 안정성 물리 추론 AI 경진대회                        ║\n"
        f"╠══════════════════════════════════════════════════════════════════════╣\n"
        f"║  Backbone: {CFG.backbone:<56s}║\n"
        f"║  Image Size: {CFG.img_size:<54d}║\n"
        f"║  Device: {CFG.device:<58s}║\n"
        f"║  Output dir: {CFG.output_dir:<54s}║\n"
        f"║  Seeds: {str(get_target_seeds(CFG.seed, CFG.n_seeds)):<59s}║\n"
        f"╚══════════════════════════════════════════════════════════════════════╝\n"
    )

    train_final_models()


if __name__ == "__main__":
    main()
