#!/usr/bin/env python3
"""
===============================================================================
Video-Augmented Training Pipeline
===============================================================================

Extracts frames from simulation.mp4 to multiply training data 5-10x.

Strategy:
  - Stable structures: extract 10 frames (structure doesn't move, all valid)
  - Unstable structures: extract 5 frames from first 1.5 seconds only
    (before significant collapse — test images show initial state)
  - Each extracted frame pairs with original top.png
  - Trains RGB models on expanded dataset → blend with Depth V1

Usage:
  # Step 1: Extract frames (~10 min)
  py -3.12 video_pipeline.py --phase extract

  # Step 2: Train RGB models on expanded data (~2 hrs)
  py -3.12 video_pipeline.py --phase train

  # Step 3: Blend with Depth V1 + generate submissions
  py -3.12 video_pipeline.py --phase ensemble

  # Or all:
  py -3.12 video_pipeline.py --phase all
===============================================================================
"""

import os
import math
import random
import argparse
import warnings
import shutil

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
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False
    print("ERROR: pip install opencv-python")

try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    HAS_ALBUM = True
except ImportError:
    HAS_ALBUM = False

warnings.filterwarnings('ignore')

# ============================================================================
DATA_DIR = "./open"
FRAMES_DIR = "./open/train_frames"   # Extracted frames stored here
CKPT_DIR = "./checkpoints_video"
DEPTH_V1_DIR = "./checkpoints_depth"  # Existing Depth V1 models
OUT_DIR = "./submission"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BACKBONE = "convnext_small.fb_in22k_ft_in1k_384"
IMG_SIZE = 384
BATCH_SIZE = 4
ACCUM_STEPS = 8
LR = 1.5e-4       # Slightly lower — more data means less aggressive LR needed
MIN_LR = 1e-6
WEIGHT_DECAY = 1e-2
WARMUP_EPOCHS = 2
LABEL_SMOOTHING = 0.05
EPOCHS = 20        # Fewer epochs — more data means faster convergence
NUM_WORKERS = 0
USE_AMP = True
TTA_COUNT = 15

# Stable: extract 10 frames evenly across full video
# Unstable: extract 5 frames from first 1.5 seconds (45 frames at 30fps)
STABLE_N_FRAMES = 10
UNSTABLE_N_FRAMES = 5
UNSTABLE_MAX_FRAME = 45   # 1.5 seconds at 30fps

SEEDS_RGB = [142, 242, 342]   # Proven best RGB seeds
SEEDS_DEPTH = [42, 142, 242]  # Proven best Depth seeds


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================================
# PHASE 1: EXTRACT FRAMES
# ============================================================================
def phase_extract():
    print(f"\n{'='*60}")
    print(f"EXTRACTING FRAMES FROM SIMULATION VIDEOS")
    print(f"{'='*60}\n")

    if not HAS_CV2:
        print("ERROR: opencv-python required")
        return

    train_df = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    os.makedirs(FRAMES_DIR, exist_ok=True)

    # Build expanded dataframe
    expanded_rows = []
    total_frames = 0

    for _, row in tqdm(train_df.iterrows(), total=len(train_df), desc="Extracting"):
        sid = row["id"]
        label = row["label"]
        video_path = os.path.join(DATA_DIR, "train", sid, "simulation.mp4")

        if not os.path.exists(video_path):
            # No video — just use original image
            expanded_rows.append({
                "id": sid,
                "label": label,
                "front_path": os.path.join(DATA_DIR, "train", sid, "front.png"),
                "top_path": os.path.join(DATA_DIR, "train", sid, "top.png"),
                "source": "original",
            })
            continue

        # Always include original
        expanded_rows.append({
            "id": sid,
            "label": label,
            "front_path": os.path.join(DATA_DIR, "train", sid, "front.png"),
            "top_path": os.path.join(DATA_DIR, "train", sid, "top.png"),
            "source": "original",
        })

        # Extract frames
        cap = cv2.VideoCapture(video_path)
        n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if label == "stable":
            n_extract = STABLE_N_FRAMES
            # Evenly spaced across full video
            frame_indices = np.linspace(1, n_total - 1, n_extract, dtype=int)
        else:
            n_extract = UNSTABLE_N_FRAMES
            # Only from first 1.5 seconds
            max_frame = min(UNSTABLE_MAX_FRAME, n_total - 1)
            frame_indices = np.linspace(1, max_frame, n_extract, dtype=int)

        # Create output dir for this sample's frames
        frame_dir = os.path.join(FRAMES_DIR, sid)
        os.makedirs(frame_dir, exist_ok=True)

        for fi, frame_idx in enumerate(frame_indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                continue

            # Save frame as PNG
            frame_path = os.path.join(frame_dir, f"frame_{fi:03d}.png")
            if not os.path.exists(frame_path):
                cv2.imwrite(frame_path, frame)

            expanded_rows.append({
                "id": sid,
                "label": label,
                "front_path": frame_path,
                "top_path": os.path.join(DATA_DIR, "train", sid, "top.png"),
                "source": f"frame_{fi}",
            })
            total_frames += 1

        cap.release()

    expanded_df = pd.DataFrame(expanded_rows)
    expanded_path = os.path.join(DATA_DIR, "train_expanded.csv")
    expanded_df.to_csv(expanded_path, index=False)

    print(f"\n  Original samples: {len(train_df)}")
    print(f"  Extracted frames: {total_frames}")
    print(f"  Expanded dataset: {len(expanded_df)} samples")
    print(f"  Stable samples: {len(expanded_df[expanded_df['label']=='stable'])}")
    print(f"  Unstable samples: {len(expanded_df[expanded_df['label']=='unstable'])}")
    print(f"  Saved: {expanded_path}")


# ============================================================================
# DATASETS
# ============================================================================
class ExpandedRGBDataset(Dataset):
    """Loads from explicit front_path and top_path columns."""
    def __init__(self, df, transform=None, is_test=False):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.is_test = is_test

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        front = Image.open(row["front_path"]).convert("RGB")
        top = Image.open(row["top_path"]).convert("RGB")

        if self.transform and HAS_ALBUM:
            f_t = self.transform(image=np.array(front))["image"]
            t_t = self.transform(image=np.array(top))["image"]
        else:
            tf = TV.Compose([TV.Resize((IMG_SIZE, IMG_SIZE)), TV.ToTensor(),
                           TV.Normalize([.485,.456,.406],[.229,.224,.225])])
            f_t, t_t = tf(front), tf(top)

        if self.is_test:
            return [f_t, t_t]
        label = 1.0 if row["label"] == "unstable" else 0.0
        return [f_t, t_t], torch.tensor(label, dtype=torch.float32)


class StandardDataset(Dataset):
    """Standard dataset for test/dev inference."""
    def __init__(self, df, root_dir, transform=None, is_test=False, use_depth=False):
        self.df = df.reset_index(drop=True)
        self.root_dir = root_dir
        self.transform = transform
        self.is_test = is_test
        self.use_depth = use_depth

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        sid = self.df.iloc[idx]["id"]

        if self.use_depth:
            f = Image.open(os.path.join(self.root_dir, sid, "front_depth.png")).convert("L")
            t = Image.open(os.path.join(self.root_dir, sid, "top_depth.png")).convert("L")
            front, top = Image.merge("RGB", (f,f,f)), Image.merge("RGB", (t,t,t))
        else:
            front = Image.open(os.path.join(self.root_dir, sid, "front.png")).convert("RGB")
            top = Image.open(os.path.join(self.root_dir, sid, "top.png")).convert("RGB")

        if self.transform and HAS_ALBUM:
            f_t = self.transform(image=np.array(front))["image"]
            t_t = self.transform(image=np.array(top))["image"]
        else:
            tf = TV.Compose([TV.Resize((IMG_SIZE, IMG_SIZE)), TV.ToTensor(),
                           TV.Normalize([.485,.456,.406],[.229,.224,.225])])
            f_t, t_t = tf(front), tf(top)

        if self.is_test:
            return [f_t, t_t]
        label = 1.0 if self.df.iloc[idx]["label"] == "unstable" else 0.0
        return [f_t, t_t], torch.tensor(label, dtype=torch.float32)


# ============================================================================
# MODEL
# ============================================================================
class MultiViewNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(BACKBONE, pretrained=pretrained, num_classes=0)
        d = self.backbone.num_features
        self.front_proj = nn.Sequential(nn.Linear(d, d), nn.GELU())
        self.top_proj = nn.Sequential(nn.Linear(d, d), nn.GELU())
        self.cross_attn = nn.MultiheadAttention(embed_dim=d, num_heads=8, batch_first=True, dropout=0.1)
        self.attn_norm = nn.LayerNorm(d)
        self.head = nn.Sequential(
            nn.Linear(d*2, 512), nn.BatchNorm1d(512), nn.GELU(), nn.Dropout(0.3),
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
# AUGMENTATION
# ============================================================================
def get_train_tf():
    if HAS_ALBUM:
        return A.Compose([
            A.Resize(IMG_SIZE, IMG_SIZE),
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
            A.OneOf([A.GaussianBlur(blur_limit=(3,5), p=1.0), A.MotionBlur(blur_limit=5, p=1.0)], p=0.2),
            A.ToGray(p=0.15),
            A.GaussNoise(var_limit=(5, 25), p=0.2),
            A.CoarseDropout(max_holes=6, max_height=30, max_width=30,
                           min_holes=1, min_height=10, min_width=10, p=0.3),
            A.Normalize([.485,.456,.406],[.229,.224,.225]),
            ToTensorV2(),
        ])
    return TV.Compose([
        TV.Resize((IMG_SIZE,IMG_SIZE)), TV.RandomHorizontalFlip(0.5),
        TV.RandomApply([TV.ColorJitter(0.3,0.3,0.3,0.05)], p=0.8),
        TV.RandomGrayscale(0.15), TV.ToTensor(),
        TV.Normalize([.485,.456,.406],[.229,.224,.225]),
    ])


def get_val_tf():
    if HAS_ALBUM:
        return A.Compose([A.Resize(IMG_SIZE,IMG_SIZE),
                          A.Normalize([.485,.456,.406],[.229,.224,.225]), ToTensorV2()])
    return TV.Compose([TV.Resize((IMG_SIZE,IMG_SIZE)), TV.ToTensor(),
                      TV.Normalize([.485,.456,.406],[.229,.224,.225])])


def get_tta_tf():
    if HAS_ALBUM:
        return A.Compose([
            A.Resize(IMG_SIZE,IMG_SIZE), A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.7),
            A.Perspective(scale=(0.01, 0.04), p=0.3),
            A.Normalize([.485,.456,.406],[.229,.224,.225]), ToTensorV2(),
        ])
    return None


# ============================================================================
# TRAINING UTILS
# ============================================================================
class SmoothBCELoss(nn.Module):
    def __init__(self, s=0.05):
        super().__init__()
        self.s = s; self.bce = nn.BCEWithLogitsLoss()
    def forward(self, logits, targets):
        return self.bce(logits, targets * (1-self.s) + 0.5*self.s)

class CosineWarmup:
    def __init__(self, opt, warmup, total, min_lr=1e-6):
        self.opt, self.w, self.t, self.m = opt, warmup, total, min_lr
        self.base = [pg['lr'] for pg in opt.param_groups]
    def step(self, e):
        f = (e+1)/self.w if e < self.w else 0.5*(1+math.cos(math.pi*(e-self.w)/max(1,self.t-self.w)))
        for pg, b in zip(self.opt.param_groups, self.base):
            pg['lr'] = max(self.m, b*f)

def logloss(y, p, eps=1e-15):
    p = np.clip(p, eps, 1-eps)
    return -np.mean(y*np.log(p) + (1-y)*np.log(1-p))

def apply_temp(p, t):
    p = np.clip(p, 1e-6, 1-1e-6)
    logits = np.clip(np.log(p/(1-p)) / t, -20, 20)
    return np.clip(1/(1+np.exp(-logits)), 1e-4, 1-1e-4)

@torch.no_grad()
def get_probs(model, loader):
    model.eval()
    ps = []
    for batch in loader:
        if isinstance(batch, (list,tuple)) and len(batch)==2 and isinstance(batch[1], torch.Tensor) and batch[1].dim()==1:
            views, _ = batch
        else:
            views = batch
        views = [v.to(DEVICE) for v in views]
        with torch.amp.autocast('cuda', enabled=USE_AMP):
            ps.extend(torch.sigmoid(model(views)).cpu().numpy())
    return np.array(ps)

def train_epoch(model, loader, crit, opt, scaler, epoch):
    model.train(); total, n = 0, 0; opt.zero_grad()
    for i, (views, labels) in enumerate(tqdm(loader, desc=f"    Ep{epoch}", leave=False)):
        views = [v.to(DEVICE) for v in views]; labels = labels.to(DEVICE)
        with torch.amp.autocast('cuda', enabled=USE_AMP):
            loss = crit(model(views), labels) / ACCUM_STEPS
        scaler.scale(loss).backward()
        if (i+1) % ACCUM_STEPS == 0 or (i+1) == len(loader):
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad()
        total += loss.item()*ACCUM_STEPS; n += 1
    return total/n

def save_sub(ids, p, path):
    p = np.clip(p, 1e-4, 1-1e-4)
    pd.DataFrame({"id": ids, "unstable_prob": p, "stable_prob": 1-p}).to_csv(
        path, index=False, encoding="utf-8-sig")


# ============================================================================
# PHASE 2: TRAIN VIDEO-AUGMENTED RGB MODELS
# ============================================================================
def phase_train():
    print(f"\n{'='*60}")
    print(f"TRAINING VIDEO-AUGMENTED RGB MODELS")
    print(f"{'='*60}")

    expanded_path = os.path.join(DATA_DIR, "train_expanded.csv")
    if not os.path.exists(expanded_path):
        print("ERROR: Run --phase extract first")
        return

    expanded_df = pd.read_csv(expanded_path)
    dev_df = pd.read_csv(os.path.join(DATA_DIR, "dev.csv"))
    dev_labels = np.array([1.0 if l=="unstable" else 0.0 for l in dev_df["label"]])

    print(f"  Expanded train: {len(expanded_df)} samples")
    print(f"  Dev: {len(dev_df)} samples")
    print(f"  Seeds: {SEEDS_RGB}")

    os.makedirs(CKPT_DIR, exist_ok=True)

    # Dev loader (standard format)
    dev_ds = StandardDataset(dev_df, os.path.join(DATA_DIR, "dev"), get_val_tf())
    dev_loader = DataLoader(dev_ds, batch_size=BATCH_SIZE*2, shuffle=False,
                           num_workers=NUM_WORKERS, pin_memory=True)

    # Also include dev in training (standard images, not video frames)
    dev_train_rows = []
    for _, row in dev_df.iterrows():
        dev_train_rows.append({
            "id": row["id"],
            "label": row["label"],
            "front_path": os.path.join(DATA_DIR, "dev", row["id"], "front.png"),
            "top_path": os.path.join(DATA_DIR, "dev", row["id"], "top.png"),
            "source": "dev",
        })
    dev_train_df = pd.DataFrame(dev_train_rows)

    # Combine expanded train + dev
    combined_df = pd.concat([expanded_df, dev_train_df], ignore_index=True)
    print(f"  Combined (expanded train + dev): {len(combined_df)} samples")

    for seed in SEEDS_RGB:
        save_path = os.path.join(CKPT_DIR, f"video_rgb_seed{seed}.pth")
        if os.path.exists(save_path):
            print(f"\n    Seed {seed} exists, skipping")
            continue

        print(f"\n    --- Video RGB Seed {seed} ---")
        seed_everything(seed)

        train_ds = ExpandedRGBDataset(combined_df, get_train_tf())
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                                 num_workers=NUM_WORKERS, pin_memory=True, drop_last=True)

        model = MultiViewNet(pretrained=True).to(DEVICE)
        crit = SmoothBCELoss(LABEL_SMOOTHING)
        opt = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        sched = CosineWarmup(opt, WARMUP_EPOCHS, EPOCHS, MIN_LR)
        scaler = torch.amp.GradScaler('cuda', enabled=USE_AMP)

        for epoch in range(1, EPOCHS + 1):
            sched.step(epoch - 1)
            loss = train_epoch(model, train_loader, crit, opt, scaler, epoch)
            if epoch % 5 == 0 or epoch == EPOCHS:
                probs = get_probs(model, dev_loader)
                ll = logloss(dev_labels, probs)
                acc = np.mean((probs > 0.5) == dev_labels)
                print(f"    Ep {epoch:2d} | Loss: {loss:.4f} | Dev LL: {ll:.4f} Acc: {acc:.3f}")
            else:
                print(f"    Ep {epoch:2d} | Loss: {loss:.4f}")

        torch.save(model.state_dict(), save_path)
        probs = get_probs(model, dev_loader)
        ll = logloss(dev_labels, probs)
        print(f"    ✅ Saved: {save_path} (Dev LL={ll:.4f})")

        del model, opt, scaler; torch.cuda.empty_cache()


# ============================================================================
# PHASE 3: ENSEMBLE + BLEND WITH DEPTH V1
# ============================================================================
def phase_ensemble():
    print(f"\n{'='*60}")
    print(f"ENSEMBLE: Video-RGB + Depth V1")
    print(f"{'='*60}\n")

    test_df = pd.read_csv(os.path.join(DATA_DIR, "sample_submission.csv"))
    dev_df = pd.read_csv(os.path.join(DATA_DIR, "dev.csv"))
    dev_labels = np.array([1.0 if l=="unstable" else 0.0 for l in dev_df["label"]])
    ids = test_df["id"]
    os.makedirs(OUT_DIR, exist_ok=True)

    # --- Video-RGB TTA ---
    rgb_paths = [os.path.join(CKPT_DIR, f"video_rgb_seed{s}.pth") for s in SEEDS_RGB]
    rgb_paths = [p for p in rgb_paths if os.path.exists(p)]
    print(f"Video-RGB models: {[os.path.basename(p) for p in rgb_paths]}")

    all_rgb_dev, all_rgb_test = [], []
    print(f"\n--- Video-RGB TTA ({TTA_COUNT}×{len(rgb_paths)}) ---")

    for p in rgb_paths:
        model = MultiViewNet(pretrained=False).to(DEVICE)
        model.load_state_dict(torch.load(p, map_location=DEVICE, weights_only=True))

        d_l = DataLoader(StandardDataset(dev_df, os.path.join(DATA_DIR,"dev"), get_val_tf()),
                        batch_size=BATCH_SIZE*2, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
        t_l = DataLoader(StandardDataset(test_df, os.path.join(DATA_DIR,"test"), get_val_tf(), is_test=True),
                        batch_size=BATCH_SIZE*2, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

        probs = get_probs(model, d_l)
        ll = logloss(dev_labels, probs)
        print(f"  {os.path.basename(p)}: Dev LL={ll:.4f}")
        all_rgb_dev.append(probs)
        all_rgb_test.append(get_probs(model, t_l))

        for _ in tqdm(range(TTA_COUNT), desc=f"  TTA {os.path.basename(p)}", leave=False):
            d_tta = DataLoader(StandardDataset(dev_df, os.path.join(DATA_DIR,"dev"), get_tta_tf()),
                              batch_size=BATCH_SIZE*2, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
            t_tta = DataLoader(StandardDataset(test_df, os.path.join(DATA_DIR,"test"), get_tta_tf(), is_test=True),
                              batch_size=BATCH_SIZE*2, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
            all_rgb_dev.append(get_probs(model, d_tta))
            all_rgb_test.append(get_probs(model, t_tta))

        del model; torch.cuda.empty_cache()

    rgb_dev = np.mean(all_rgb_dev, axis=0)
    rgb_test = np.mean(all_rgb_test, axis=0)
    rgb_ll = logloss(dev_labels, rgb_dev)
    print(f"  Video-RGB ensemble: Dev LL={rgb_ll:.4f}")

    # --- Depth V1 TTA ---
    depth_paths = [os.path.join(DEPTH_V1_DIR, f"depth_seed{s}.pth") for s in SEEDS_DEPTH]
    depth_paths = [p for p in depth_paths if os.path.exists(p)]
    print(f"\nDepth V1 models: {[os.path.basename(p) for p in depth_paths]}")

    all_depth_dev, all_depth_test = [], []
    print(f"\n--- Depth V1 TTA ({TTA_COUNT}×{len(depth_paths)}) ---")

    for p in depth_paths:
        model = MultiViewNet(pretrained=False).to(DEVICE)
        model.load_state_dict(torch.load(p, map_location=DEVICE, weights_only=True))

        d_l = DataLoader(StandardDataset(dev_df, os.path.join(DATA_DIR,"dev"), get_val_tf(), use_depth=True),
                        batch_size=BATCH_SIZE*2, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
        t_l = DataLoader(StandardDataset(test_df, os.path.join(DATA_DIR,"test"), get_val_tf(), is_test=True, use_depth=True),
                        batch_size=BATCH_SIZE*2, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

        probs = get_probs(model, d_l)
        ll = logloss(dev_labels, probs)
        print(f"  {os.path.basename(p)}: Dev LL={ll:.4f}")
        all_depth_dev.append(probs)
        all_depth_test.append(get_probs(model, t_l))

        for _ in tqdm(range(TTA_COUNT), desc=f"  TTA {os.path.basename(p)}", leave=False):
            d_tta = DataLoader(StandardDataset(dev_df, os.path.join(DATA_DIR,"dev"), get_tta_tf(), use_depth=True),
                              batch_size=BATCH_SIZE*2, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
            t_tta = DataLoader(StandardDataset(test_df, os.path.join(DATA_DIR,"test"), get_tta_tf(), is_test=True, use_depth=True),
                              batch_size=BATCH_SIZE*2, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
            all_depth_dev.append(get_probs(model, d_tta))
            all_depth_test.append(get_probs(model, t_tta))

        del model; torch.cuda.empty_cache()

    depth_dev = np.mean(all_depth_dev, axis=0)
    depth_test = np.mean(all_depth_test, axis=0)
    depth_ll = logloss(dev_labels, depth_dev)
    print(f"  Depth V1 ensemble: Dev LL={depth_ll:.4f}")

    # --- Generate blended submissions ---
    print(f"\n--- Generating submissions ---")

    for w_rgb in [0.50, 0.45, 0.55]:
        blend_test = w_rgb * rgb_test + (1 - w_rgb) * depth_test
        blend_dev = w_rgb * rgb_dev + (1 - w_rgb) * depth_dev

        # Raw
        save_sub(ids, np.clip(blend_test, 1e-4, 1-1e-4),
                os.path.join(OUT_DIR, f"sub_video_w{w_rgb:.2f}_raw.csv"))

        for t in [0.35, 0.38, 0.40, 0.42, 0.45, 0.48, 0.50]:
            scaled = apply_temp(blend_test, t)
            dev_scaled = apply_temp(blend_dev, t)
            dev_ll = logloss(dev_labels, dev_scaled)
            n_conf = np.sum((scaled > 0.95) | (scaled < 0.05))
            fname = f"sub_video_w{w_rgb:.2f}_T{t:.2f}.csv"
            save_sub(ids, scaled, os.path.join(OUT_DIR, fname))
            ll_str = f"{dev_ll:.6f}" if not np.isnan(dev_ll) else "NaN"
            print(f"  {fname}: Dev LL={ll_str} conf={n_conf}")

    # --- Compare with original RGB ---
    print(f"\n--- Video-RGB vs Original-RGB comparison ---")
    # Load original best predictions if available
    orig_path = os.path.join(OUT_DIR, "sub_blend50_T0.40.csv")
    if os.path.exists(orig_path):
        orig = pd.read_csv(orig_path)["unstable_prob"].values
        new = apply_temp(0.5 * rgb_test + 0.5 * depth_test, 0.40)
        diff = np.abs(orig - new)
        flipped = np.sum((orig > 0.5) != (new > 0.5))
        print(f"  Flipped predictions: {flipped}")
        print(f"  Mean |diff|: {np.mean(diff):.4f}")
        big = np.where(diff > 0.05)[0]
        if len(big) > 0:
            print(f"  Biggest changes:")
            for i in sorted(big, key=lambda x: -diff[x])[:15]:
                print(f"    {ids.iloc[i]}: orig={orig[i]:.4f} new={new[i]:.4f} diff={diff[i]:.4f}")

    print(f"\n✅ Submit sub_video_w0.50_T0.40.csv first (direct comparison with 0.0083)")


# ============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", required=True, choices=["extract", "train", "ensemble", "all"])
    args = parser.parse_args()

    print(f"""
╔══════════════════════════════════════════════════════════════╗
║  Video-Augmented Training Pipeline                           ║
╠══════════════════════════════════════════════════════════════╣
║  Phase: {args.phase:<52s}║
║  Device: {DEVICE:<51s}║
║  Video frames: stable=10, unstable=5 (first 1.5s only)       ║
║  RGB seeds: {str(SEEDS_RGB):<48s}║
║  Depth V1 seeds: {str(SEEDS_DEPTH):<43s}║
╚══════════════════════════════════════════════════════════════╝
    """)

    if args.phase in ("extract", "all"):
        phase_extract()
    if args.phase in ("train", "all"):
        phase_train()
    if args.phase in ("ensemble", "all"):
        phase_ensemble()


if __name__ == "__main__":
    main()
