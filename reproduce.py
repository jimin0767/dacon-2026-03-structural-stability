#!/usr/bin/env python3
"""
===============================================================================
구조물 안정성 물리 추론 AI 경진대회 — Reproduction Script
===============================================================================

This script reproduces the final submission end-to-end:
  1. Generate depth maps        (create_depth.py)
  2. Train RGB models           (train_rgb.py)
  3. Train Depth models         (train_depth.py)
  4. Extract video frames & train video-augmented RGB models (train_video.py)
  5. Blend all models → submission CSV  (final.py)

Prerequisites:
  - Python 3.12+
  - CUDA GPU recommended (tested on RTX 3060)
  - pip install torch torchvision timm albumentations tqdm pandas pillow
  - pip install transformers   (for depth map generation)
  - pip install opencv-python  (for video frame extraction)

Directory structure expected:
  ./open/
    ├── train/           (training images + simulation.mp4)
    ├── dev/             (development images)
    ├── test/            (test images)
    ├── train.csv
    ├── dev.csv
    └── sample_submission.csv

Usage:
  # Full reproduction from scratch (~8-10 hours with GPU):
  python reproduce.py --all

  # Individual steps:
  python reproduce.py --step depth-maps
  python reproduce.py --step train-rgb
  python reproduce.py --step train-depth
  python reproduce.py --step train-video
  python reproduce.py --step inference

  # Inference only (if checkpoints already exist):
  python reproduce.py --step inference

Output:
  ./submission/real_final_reproduced.csv
===============================================================================
"""

import argparse
import subprocess
import sys
import os
from pathlib import Path


STEPS = {
    "depth-maps": {
        "desc": "Generate depth maps using Depth-Anything-V2-Small",
        "cmd": [sys.executable, "create_depth.py"],
        "check_output": ["open/train/TRAIN_0001/front_depth.png"],
    },
    "train-rgb": {
        "desc": "Train RGB models (3 seeds × 30 epochs)",
        "cmd": [sys.executable, "train_rgb.py", "--data-dir", "./open", "--output-dir", "./checkpoints"],
        "check_output": [
            "checkpoints/final_seed142.pth",
            "checkpoints/final_seed242.pth",
            "checkpoints/final_seed342.pth",
        ],
    },
    "train-depth": {
        "desc": "Train Depth models (3 seeds × 30 epochs)",
        "cmd": [sys.executable, "train_depth.py", "--data-dir", "./open", "--output-dir", "./checkpoints_depth"],
        "check_output": [
            "checkpoints_depth/depth_seed42.pth",
            "checkpoints_depth/depth_seed142.pth",
            "checkpoints_depth/depth_seed242.pth",
        ],
    },
    "train-video": {
        "desc": "Extract video frames & train video-augmented RGB models",
        "cmd": [sys.executable, "train_video.py", "--phase", "extract"],
        "cmd2": [sys.executable, "train_video.py", "--phase", "train"],
        "check_output": [
            "checkpoints_video/video_rgb_seed142.pth",
            "checkpoints_video/video_rgb_seed242.pth",
            "checkpoints_video/video_rgb_seed342.pth",
        ],
    },
    "inference": {
        "desc": "Blend all models → final submission CSV",
        "cmd": [
            sys.executable, "final.py", "real_final_meta.json",
            "--data-dir", "./open",
            "--rgb-ckpt-dir", "./checkpoints",
            "--depth-ckpt-dir", "./checkpoints_depth",
            "--video-ckpt-dir", "./checkpoints_video",
        ],
        "check_output": ["submission/real_final_reproduced.csv"],
    },
}

STEP_ORDER = ["depth-maps", "train-rgb", "train-depth", "train-video", "inference"]


def check_prerequisites():
    """Verify the data directory exists."""
    data_dir = Path("./open")
    required = ["train.csv", "dev.csv", "sample_submission.csv", "train", "dev", "test"]
    missing = [r for r in required if not (data_dir / r).exists()]
    if missing:
        print(f"ERROR: Missing in ./open/: {missing}")
        print("Please place the competition data in ./open/ directory.")
        sys.exit(1)
    print("✓ Data directory OK")


def check_scripts():
    """Verify all required scripts exist."""
    scripts = [
        "create_depth.py",
        "train_rgb.py",
        "train_depth.py",
        "train_video.py",
        "trial1_dynamic_disagreement_blend_fixed.py",
        "final.py",
        "real_final_meta.json",
    ]
    missing = [s for s in scripts if not Path(s).exists()]
    if missing:
        print(f"ERROR: Missing scripts: {missing}")
        sys.exit(1)
    print("✓ All scripts present")


def step_already_done(step_name: str) -> bool:
    """Check if a step's outputs already exist."""
    outputs = STEPS[step_name]["check_output"]
    return all(Path(p).exists() for p in outputs)


def run_step(step_name: str, force: bool = False):
    """Run a single pipeline step."""
    step = STEPS[step_name]
    print(f"\n{'='*60}")
    print(f"Step: {step_name}")
    print(f"  {step['desc']}")
    print(f"{'='*60}")

    if not force and step_already_done(step_name):
        print(f"  → Outputs already exist. Skipping. (use --force to re-run)")
        return

    result = subprocess.run(step["cmd"], cwd=os.getcwd())
    if result.returncode != 0:
        print(f"\nERROR: Step '{step_name}' failed with return code {result.returncode}")
        sys.exit(1)

    # Some steps have a second command (e.g., video: extract then train)
    if "cmd2" in step:
        result2 = subprocess.run(step["cmd2"], cwd=os.getcwd())
        if result2.returncode != 0:
            print(f"\nERROR: Step '{step_name}' (part 2) failed with return code {result2.returncode}")
            sys.exit(1)

    print(f"  ✅ Step '{step_name}' completed.")


def main():
    parser = argparse.ArgumentParser(
        description="구조물 안정성 물리 추론 AI 경진대회 — Full Reproduction"
    )
    parser.add_argument(
        "--all", action="store_true",
        help="Run the entire pipeline from scratch",
    )
    parser.add_argument(
        "--step", choices=STEP_ORDER,
        help="Run a specific step only",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Re-run even if outputs already exist",
    )
    parser.add_argument(
        "--skip-checks", action="store_true",
        help="Skip prerequisite checks",
    )
    args = parser.parse_args()

    if not args.all and not args.step:
        parser.print_help()
        print("\nExamples:")
        print("  python reproduce.py --all           # Full reproduction")
        print("  python reproduce.py --step inference # Inference only")
        sys.exit(0)

    print("="*60)
    print("구조물 안정성 물리 추론 AI 경진대회")
    print("Reproduction Pipeline")
    print("="*60)

    if not args.skip_checks:
        check_prerequisites()
        check_scripts()

    if args.step:
        run_step(args.step, force=args.force)
    else:
        for step_name in STEP_ORDER:
            run_step(step_name, force=args.force)

    # Final summary
    final_csv = Path("submission/real_final_reproduced.csv")
    if final_csv.exists():
        import pandas as pd
        df = pd.read_csv(final_csv)
        n_hard_0 = (df["unstable_prob"] == 0.0).sum()
        n_hard_1 = (df["unstable_prob"] == 1.0).sum()
        n_soft = len(df) - n_hard_0 - n_hard_1
        print(f"\n{'='*60}")
        print(f"✅ DONE — Final submission: {final_csv}")
        print(f"   Rows: {len(df)}")
        print(f"   Hard unstable (1.0): {n_hard_1}")
        print(f"   Hard stable   (0.0): {n_hard_0}")
        print(f"   Soft predictions:    {n_soft}")
        print(f"{'='*60}")


if __name__ == "__main__":
    main()
