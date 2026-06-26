#!/usr/bin/env python3
r"""
Standalone submission reproducer from metadata JSON.

This script does not depend on `autotune_benchmark.py`. It reads the winning
params from a metadata JSON, generates only the required checkpoint caches if
they are missing, rebuilds the exact submission, and optionally compares the
result against a reference CSV.

Examples:
.\.venv\Scripts\python.exe .\reproduce_tuning_best.py
.\.venv\Scripts\python.exe .\reproduce_tuning_best.py .\submission\realbest_meta.json
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

import torch
import torchvision.transforms as TV

import trial1_dynamic_disagreement_blend_fixed as base


DEFAULT_DATA_DIR = Path("D:/dataset/phsi") if Path("D:/dataset/phsi").exists() else Path("./open")
DEFAULT_CACHE_DIR = Path("./submission/tuning_cache")
DEFAULT_VIDEO_CKPT_DIR = Path("./checkpoints_video")
DEFAULT_META = Path("./submission/tuning_best_meta.json")
DEFAULT_OUTPUT = None
DEFAULT_REFERENCE = None


@dataclass(frozen=True)
class PresetSpec:
    name: str
    image_kind: str


@dataclass
class PredictionLibrary:
    ids: np.ndarray
    rgb: dict[str, np.ndarray]
    depth: dict[str, np.ndarray]
    video: dict[str, np.ndarray]
    cache_tta_count: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rebuild a submission from a metadata JSON.")
    parser.add_argument("meta", nargs="?", type=Path, default=DEFAULT_META)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--rgb-ckpt-dir", type=Path, default=None)
    parser.add_argument("--depth-ckpt-dir", type=Path, default=None)
    parser.add_argument("--video-ckpt-dir", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--rerun-inference", choices=["auto", "always", "never"], default="auto")
    parser.add_argument("--device", type=str, default=("cuda" if torch.cuda.is_available() else "cpu"))
    parser.add_argument("--batch-size", type=int, default=base.BATCH_SIZE)
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def clip_probs(values: np.ndarray | pd.Series) -> np.ndarray:
    return np.clip(np.asarray(values, dtype=np.float64), base.EPS, 1.0 - base.EPS)


def prob_to_logit(values: np.ndarray) -> np.ndarray:
    values = clip_probs(values)
    return np.log(values) - np.log1p(-values)


def logit_to_prob(values: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(values, dtype=np.float64), -50.0, 50.0)
    return clip_probs(1.0 / (1.0 + np.exp(-values)))


def temperature_scale(probs: np.ndarray, temperature: float) -> np.ndarray:
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    return logit_to_prob(prob_to_logit(probs) / float(temperature))


def normalize_weights(weights: np.ndarray) -> np.ndarray:
    weights = np.asarray(weights, dtype=np.float64)
    weights = np.clip(weights, 1e-8, None)
    return weights / weights.sum()


def load_meta(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Metadata JSON not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_path(override: Path | None, meta_value: str | None, default: Path) -> Path:
    if override is not None:
        return override
    if meta_value:
        return Path(meta_value)
    return default


def derive_reference_path(meta_path: Path) -> Path:
    stem = meta_path.stem
    if stem.endswith("_meta"):
        candidate = meta_path.with_name(f"{stem[:-5]}.csv")
        if candidate.exists():
            return candidate
    if "_meta" in stem:
        candidate = meta_path.with_name(f"{stem.replace('_meta', '')}.csv")
        if candidate.exists():
            return candidate
    return meta_path.with_name(f"{stem}.csv")


def derive_output_path(meta_path: Path) -> Path:
    stem = meta_path.stem
    if stem.endswith("_meta"):
        return meta_path.with_name(f"{stem[:-5]}_reproduced.csv")
    if "_meta" in stem:
        return meta_path.with_name(f"{stem.replace('_meta', '')}_reproduced.csv")
    return meta_path.with_name(f"{stem}_reproduced.csv")


def required_specs_from_params(params: dict) -> tuple[list[PresetSpec], list[PresetSpec], list[PresetSpec]]:
    rgb_specs = [PresetSpec(str(params["rgb_preset"]), "rgb")]
    depth_specs = [PresetSpec(str(params["depth_preset"]), "depth")]
    video_specs: list[PresetSpec] = []
    if bool(params.get("use_video_branch")) and params.get("video_preset"):
        video_specs = [PresetSpec(str(params["video_preset"]), "video")]
    return rgb_specs, depth_specs, video_specs


def center_crop(image: Image.Image, keep_ratio: float) -> Image.Image:
    width, height = image.size
    new_width = max(1, int(round(width * keep_ratio)))
    new_height = max(1, int(round(height * keep_ratio)))
    left = (width - new_width) // 2
    top = (height - new_height) // 2
    return image.crop((left, top, left + new_width, top + new_height))


def letterbox_to_square(image: Image.Image, size: int) -> Image.Image:
    contained = ImageOps.contain(image, (size, size), method=Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (size, size), color=(0, 0, 0))
    offset = ((size - contained.size[0]) // 2, (size - contained.size[1]) // 2)
    canvas.paste(contained, offset)
    return canvas


def maybe_equalize_depth_rgb(image: Image.Image) -> Image.Image:
    gray = image.convert("L")
    gray = ImageOps.equalize(gray)
    return Image.merge("RGB", (gray, gray, gray))


def suppress_checkerboard_texture(image: Image.Image, blur_radius: float = 0.8) -> Image.Image:
    width, height = image.size
    small = image.resize((max(32, width // 2), max(32, height // 2)), Image.Resampling.BILINEAR)
    large = small.resize((width, height), Image.Resampling.BICUBIC)
    if blur_radius > 0:
        large = large.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    return large


def preprocess_image(image: Image.Image, preset_name: str, image_kind: str) -> Image.Image:
    img = image.copy()

    if preset_name == "base":
        return img
    if preset_name == "checker_suppress":
        img = suppress_checkerboard_texture(img, blur_radius=0.9)
        img = ImageEnhance.Contrast(img).enhance(1.05)
        return img
    if preset_name == "checker_desaturate":
        if image_kind in {"rgb", "video"}:
            img = ImageEnhance.Color(img).enhance(0.10)
        img = suppress_checkerboard_texture(img, blur_radius=0.6)
        return ImageOps.autocontrast(img)
    if preset_name == "checker_blur_contrast":
        img = img.filter(ImageFilter.MedianFilter(size=3))
        img = suppress_checkerboard_texture(img, blur_radius=0.5)
        img = ImageOps.autocontrast(img)
        return ImageEnhance.Contrast(img).enhance(1.12)
    if preset_name == "light_sharpen":
        return img.filter(ImageFilter.UnsharpMask(radius=1.5, percent=120, threshold=3))
    if preset_name == "edge_boost":
        img = ImageOps.autocontrast(img)
        img = img.filter(ImageFilter.UnsharpMask(radius=2.0, percent=180, threshold=2))
        return ImageEnhance.Contrast(img).enhance(1.15)
    if preset_name == "high_contrast":
        img = ImageOps.autocontrast(img)
        img = ImageEnhance.Contrast(img).enhance(1.35)
        return ImageEnhance.Brightness(img).enhance(1.05)
    if preset_name == "center_crop_90":
        return center_crop(img, 0.90)
    if preset_name == "letterbox_preserve":
        return letterbox_to_square(img, base.IMG_SIZE)
    if preset_name == "depth_edge_boost":
        img = maybe_equalize_depth_rgb(img) if image_kind == "depth" else img
        img = img.filter(ImageFilter.UnsharpMask(radius=2.5, percent=200, threshold=2))
        return ImageEnhance.Contrast(img).enhance(1.20)
    if preset_name == "depth_equalize":
        return maybe_equalize_depth_rgb(img) if image_kind == "depth" else img
    raise ValueError(f"Unsupported preset: {preset_name}")


class PresetTransform:
    def __init__(self, preset_name: str, image_kind: str, use_tta: bool):
        self.preset_name = preset_name
        self.image_kind = image_kind
        self.use_tta = use_tta
        self.random_aug = TV.Compose([
            TV.RandomHorizontalFlip(p=0.5),
            TV.RandomPerspective(distortion_scale=0.08, p=0.25, fill=0),
            TV.ColorJitter(brightness=0.08, contrast=0.12, saturation=0.08, hue=0.02),
        ])
        self.to_tensor = TV.Compose([
            TV.Resize((base.IMG_SIZE, base.IMG_SIZE)),
            TV.ToTensor(),
            TV.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def __call__(self, image: Image.Image):
        img = preprocess_image(image, self.preset_name, self.image_kind)
        if self.use_tta:
            img = self.random_aug(img)
        return self.to_tensor(img)


def build_transform(preset_name: str, image_kind: str, use_tta: bool):
    return PresetTransform(preset_name=preset_name, image_kind=image_kind, use_tta=use_tta)


def discover_video_checkpoints(video_ckpt_dir: Path) -> list[str]:
    if not video_ckpt_dir.exists():
        return []
    return sorted(path.name for path in video_ckpt_dir.glob("*.pth") if path.is_file())


def cache_file_path(
    cache_dir: Path,
    split_name: str,
    image_kind: str,
    checkpoint_name: str,
    preset_name: str,
    tta_count: int,
) -> Path:
    safe_ckpt = Path(checkpoint_name).stem
    return cache_dir / f"{split_name}_{image_kind}_{safe_ckpt}__preset_{preset_name}__tta{tta_count}.csv"


@torch.no_grad()
def predict_single_checkpoint(
    checkpoint_path: Path,
    df: pd.DataFrame,
    split_root: Path,
    image_kind: str,
    preset_name: str,
    device: str,
    tta_count: int,
) -> np.ndarray:
    model = base.MultiViewNet(pretrained=False).to(device)
    state_dict = base.load_state_dict_compat(str(checkpoint_path), device)
    model.load_state_dict(state_dict, strict=True)

    base_loader = base.build_loader(
        df=df,
        split_root=str(split_root),
        image_kind=image_kind,
        transform=build_transform(preset_name, image_kind, use_tta=False),
        is_test=True,
    )
    preds = [base.predict_probs(model, base_loader, device)]

    for _ in range(tta_count):
        tta_loader = base.build_loader(
            df=df,
            split_root=str(split_root),
            image_kind=image_kind,
            transform=build_transform(preset_name, image_kind, use_tta=True),
            is_test=True,
        )
        preds.append(base.predict_probs(model, tta_loader, device))

    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    return clip_probs(np.mean(np.stack(preds, axis=0), axis=0))


def generate_caches_for_specs(
    *,
    cache_dir: Path,
    data_dir: Path,
    rgb_ckpt_dir: Path,
    depth_ckpt_dir: Path,
    video_ckpt_dir: Path,
    rgb_specs: list[PresetSpec],
    depth_specs: list[PresetSpec],
    video_specs: list[PresetSpec],
    video_checkpoint_names: list[str],
    tta_count: int,
    device: str,
    force: bool,
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)

    sample_sub_path = data_dir / "sample_submission.csv"
    test_root = data_dir / "test"
    base.ensure_paths_exist([str(sample_sub_path), str(test_root)], "reproduction test inputs")
    test_df = pd.read_csv(sample_sub_path)

    work_items: list[tuple[str, str, Path, PresetSpec]] = []
    for name in base.RGB_CHECKPOINTS:
        ckpt_path = rgb_ckpt_dir / name
        base.ensure_paths_exist([str(ckpt_path)], "RGB checkpoint")
        for spec in rgb_specs:
            work_items.append(("rgb", "rgb", ckpt_path, spec))
    for name in base.DEPTH_CHECKPOINTS:
        ckpt_path = depth_ckpt_dir / name
        base.ensure_paths_exist([str(ckpt_path)], "Depth checkpoint")
        for spec in depth_specs:
            work_items.append(("depth", "depth", ckpt_path, spec))
    for name in video_checkpoint_names:
        ckpt_path = video_ckpt_dir / name
        base.ensure_paths_exist([str(ckpt_path)], "Video checkpoint")
        for spec in video_specs:
            work_items.append(("video", "rgb", ckpt_path, spec))

    for cache_kind, predict_kind, ckpt_path, spec in work_items:
        out_path = cache_file_path(
            cache_dir=cache_dir,
            split_name="test",
            image_kind=cache_kind,
            checkpoint_name=ckpt_path.name,
            preset_name=spec.name,
            tta_count=tta_count,
        )
        if out_path.exists() and not force:
            continue

        probs = predict_single_checkpoint(
            checkpoint_path=ckpt_path,
            df=test_df,
            split_root=test_root,
            image_kind=predict_kind,
            preset_name=spec.name,
            device=device,
            tta_count=tta_count,
        )
        pd.DataFrame({"id": test_df["id"], "unstable_prob": probs}).to_csv(
            out_path, index=False, encoding="utf-8-sig"
        )


def load_prediction_stack(
    cache_dir: Path,
    sample_df: pd.DataFrame,
    specs: list[PresetSpec],
    checkpoint_names: list[str],
    image_kind: str,
    tta_count: int,
) -> dict[str, np.ndarray]:
    stacks: dict[str, np.ndarray] = {}
    for spec in specs:
        preds = []
        for checkpoint_name in checkpoint_names:
            path = cache_file_path(
                cache_dir=cache_dir,
                split_name="test",
                image_kind=image_kind,
                checkpoint_name=checkpoint_name,
                preset_name=spec.name,
                tta_count=tta_count,
            )
            if not path.exists():
                raise FileNotFoundError(f"Missing cache file: {path}")
            df = pd.read_csv(path)
            merged = sample_df[["id"]].merge(df[["id", "unstable_prob"]], on="id", how="left", validate="one_to_one")
            if merged["unstable_prob"].isna().any():
                raise ValueError(f"Missing IDs in cache file: {path}")
            preds.append(clip_probs(merged["unstable_prob"].to_numpy()))
        stacks[spec.name] = np.stack(preds, axis=0)
    return stacks


def maybe_generate_caches(
    *,
    args: argparse.Namespace,
    data_dir: Path,
    rgb_ckpt_dir: Path,
    depth_ckpt_dir: Path,
    video_ckpt_dir: Path,
    cache_dir: Path,
    rgb_specs: list[PresetSpec],
    depth_specs: list[PresetSpec],
    video_specs: list[PresetSpec],
    video_checkpoint_names: list[str],
    tta_count: int,
) -> None:
    required_paths: list[Path] = []
    for name in base.RGB_CHECKPOINTS:
        for spec in rgb_specs:
            required_paths.append(cache_file_path(cache_dir, "test", "rgb", name, spec.name, tta_count))
    for name in base.DEPTH_CHECKPOINTS:
        for spec in depth_specs:
            required_paths.append(cache_file_path(cache_dir, "test", "depth", name, spec.name, tta_count))
    for name in video_checkpoint_names:
        for spec in video_specs:
            required_paths.append(cache_file_path(cache_dir, "test", "video", name, spec.name, tta_count))

    missing = [path for path in required_paths if not path.exists()]
    if args.rerun_inference == "never" and missing:
        raise FileNotFoundError(
            "Missing required cache files for reproduction:\n" + "\n".join(str(path) for path in missing[:20])
        )
    if args.rerun_inference == "always" or missing:
        generate_caches_for_specs(
            cache_dir=cache_dir,
            data_dir=data_dir,
            rgb_ckpt_dir=rgb_ckpt_dir,
            depth_ckpt_dir=depth_ckpt_dir,
            video_ckpt_dir=video_ckpt_dir,
            rgb_specs=rgb_specs,
            depth_specs=depth_specs,
            video_specs=video_specs,
            video_checkpoint_names=video_checkpoint_names,
            tta_count=tta_count,
            device=args.device,
            force=(args.rerun_inference == "always"),
        )


def build_targeted_library(
    *,
    sample_df: pd.DataFrame,
    cache_dir: Path,
    rgb_specs: list[PresetSpec],
    depth_specs: list[PresetSpec],
    video_specs: list[PresetSpec],
    video_checkpoint_names: list[str],
    tta_count: int,
) -> PredictionLibrary:
    rgb_stacks = load_prediction_stack(
        cache_dir=cache_dir,
        sample_df=sample_df,
        specs=rgb_specs,
        checkpoint_names=base.RGB_CHECKPOINTS,
        image_kind="rgb",
        tta_count=tta_count,
    )
    depth_stacks = load_prediction_stack(
        cache_dir=cache_dir,
        sample_df=sample_df,
        specs=depth_specs,
        checkpoint_names=base.DEPTH_CHECKPOINTS,
        image_kind="depth",
        tta_count=tta_count,
    )
    video_stacks: dict[str, np.ndarray] = {}
    if video_specs:
        video_stacks = load_prediction_stack(
            cache_dir=cache_dir,
            sample_df=sample_df,
            specs=video_specs,
            checkpoint_names=video_checkpoint_names,
            image_kind="video",
            tta_count=tta_count,
        )
    return PredictionLibrary(
        ids=sample_df["id"].to_numpy(),
        rgb=rgb_stacks,
        depth=depth_stacks,
        video=video_stacks,
        cache_tta_count=tta_count,
    )


def weighted_modality_probability(stack: np.ndarray, weights: list[float]) -> tuple[np.ndarray, np.ndarray]:
    weights_arr = normalize_weights(np.asarray(weights, dtype=np.float64))
    logits = prob_to_logit(stack)
    modality_logits = np.tensordot(weights_arr, logits, axes=(0, 0))
    return logit_to_prob(modality_logits), np.var(stack, axis=0)


def blend_branch_probabilities(prob_a: np.ndarray, prob_b: np.ndarray, weight_b: float) -> np.ndarray:
    weight_b = float(np.clip(weight_b, 0.0, 1.0))
    weight_a = 1.0 - weight_b
    logits = weight_a * prob_to_logit(prob_a) + weight_b * prob_to_logit(prob_b)
    return logit_to_prob(logits)


def run_pipeline(params: dict, library: PredictionLibrary) -> np.ndarray:
    rgb_stack = library.rgb[params["rgb_preset"]]
    depth_stack = library.depth[params["depth_preset"]]

    rgb_prob, rgb_var = weighted_modality_probability(rgb_stack, params["rgb_weights"])
    depth_prob, depth_var = weighted_modality_probability(depth_stack, params["depth_weights"])

    has_video = bool(library.video) and bool(params.get("use_video_branch")) and bool(params.get("video_preset"))
    if has_video:
        video_stack = library.video[params["video_preset"]]
        video_prob, video_var = weighted_modality_probability(video_stack, params["video_weights"])
        color_prob = blend_branch_probabilities(rgb_prob, video_prob, params["color_video_weight"])
        color_var = np.maximum.reduce([rgb_var, video_var, np.abs(rgb_prob - video_prob)])
    else:
        color_prob = rgb_prob
        color_var = rgb_var

    color_conf = np.abs(color_prob - 0.5)
    depth_conf = np.abs(depth_prob - 0.5)
    diff = np.abs(color_prob - depth_prob)
    stronger_modality_mask = color_conf >= depth_conf
    stronger_prob = np.where(stronger_modality_mask, color_prob, depth_prob)
    spread = np.maximum(color_var, depth_var)

    color_weight = np.full_like(color_prob, 0.50, dtype=np.float64)
    depth_weight = np.full_like(depth_prob, 0.50, dtype=np.float64)

    strong_disagree = diff >= params["disagreement_threshold"]
    rgb_stronger = strong_disagree & (color_conf >= depth_conf + params["confidence_margin"])
    depth_stronger = strong_disagree & (depth_conf >= color_conf + params["confidence_margin"])

    color_weight[rgb_stronger] = params["stronger_weight"]
    depth_weight[rgb_stronger] = 1.0 - params["stronger_weight"]
    color_weight[depth_stronger] = 1.0 - params["stronger_weight"]
    depth_weight[depth_stronger] = params["stronger_weight"]

    blend_logits = color_weight * prob_to_logit(color_prob) + depth_weight * prob_to_logit(depth_prob)
    probs = logit_to_prob(blend_logits)
    probs = temperature_scale(probs, params["temperature"])

    if params.get("use_uncertainty_squeeze", False):
        ambiguity_mask = np.abs(probs - 0.5) <= params["ambiguity_threshold"]
        if ambiguity_mask.any():
            probs = probs.copy()
            probs[ambiguity_mask] = temperature_scale(probs[ambiguity_mask], params["ambiguity_temperature"])

    rescue_base_mask = (
        (diff >= params["rescue_diff_threshold"])
        & (np.abs(color_conf - depth_conf) >= params["rescue_margin"])
        & (
            (np.abs(probs - 0.5) <= params["rescue_ambiguity_threshold"])
            | (spread >= params["rescue_var_threshold"])
        )
    )
    if params["rescue_family"] == "rgb_replace":
        mask = rescue_base_mask & (color_conf >= depth_conf + params["rescue_margin"])
        probs = probs.copy()
        probs[mask] = color_prob[mask]
    elif params["rescue_family"] == "depth_replace":
        mask = rescue_base_mask & (depth_conf >= color_conf + params["rescue_margin"])
        probs = probs.copy()
        probs[mask] = depth_prob[mask]
    elif params["rescue_family"] == "stronger_interp":
        mask = rescue_base_mask
        probs = probs.copy()
        probs[mask] = clip_probs(
            (1.0 - params["rescue_alpha"]) * probs[mask] + params["rescue_alpha"] * stronger_prob[mask]
        )

    if params.get("use_extreme_push", False):
        probs = probs.copy()
        low_mask = probs <= params["low_threshold"]
        high_mask = probs >= params["high_threshold"]
        probs[low_mask] = params["low_value"]
        probs[high_mask] = params["high_value"]

    if params.get("use_final_push", False):
        probs = probs.copy()
        low_mask = probs <= params["final_low_threshold"]
        high_mask = probs >= params["final_high_threshold"]
        probs[low_mask] = 0.0
        probs[high_mask] = 1.0

    return np.clip(probs, 0.0, 1.0)


def save_submission(ids: np.ndarray, probs: np.ndarray, path: Path) -> None:
    export_probs = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    pd.DataFrame(
        {
            "id": ids,
            "unstable_prob": export_probs,
            "stable_prob": 1.0 - export_probs,
        }
    ).to_csv(path, index=False, encoding="utf-8-sig")


def compare_with_reference(output_path: Path, reference_path: Path) -> None:
    if not reference_path.exists():
        print(f"Reference skipped : {reference_path} (not found)")
        return

    output_df = pd.read_csv(output_path)
    reference_df = pd.read_csv(reference_path)
    merged = reference_df.merge(output_df, on="id", suffixes=("_ref", "_out"), how="inner", validate="one_to_one")
    if len(merged) != len(reference_df) or len(merged) != len(output_df):
        raise ValueError("Reference comparison failed because IDs do not match exactly.")

    diff = np.abs(merged["unstable_prob_ref"].to_numpy() - merged["unstable_prob_out"].to_numpy())
    print(f"Reference rows    : {len(reference_df)}")
    print(f"Mismatch count    : {int((diff > 1e-12).sum())}")
    print(f"Max abs diff      : {float(diff.max() if len(diff) else 0.0):.12f}")


def main() -> None:
    args = parse_args()
    seed_everything(42)
    base.BATCH_SIZE = args.batch_size

    if args.output is None:
        args.output = derive_output_path(args.meta)
    if args.reference is None:
        args.reference = derive_reference_path(args.meta)

    meta = load_meta(args.meta)
    params = dict(meta["best_params"])

    data_dir = resolve_path(args.data_dir, meta.get("data_dir"), DEFAULT_DATA_DIR)
    rgb_ckpt_dir = resolve_path(args.rgb_ckpt_dir, meta.get("rgb_ckpt_dir"), Path("./checkpoints"))
    depth_ckpt_dir = resolve_path(args.depth_ckpt_dir, meta.get("depth_ckpt_dir"), Path("./checkpoints_depth"))
    video_ckpt_dir = resolve_path(args.video_ckpt_dir, meta.get("video_ckpt_dir"), DEFAULT_VIDEO_CKPT_DIR)
    cache_dir = resolve_path(args.cache_dir, meta.get("cache_dir"), DEFAULT_CACHE_DIR)
    tta_count = int(meta.get("cache_tta_count", 0))

    sample_submission_path = data_dir / "sample_submission.csv"
    test_root = data_dir / "test"
    base.ensure_paths_exist([str(sample_submission_path), str(test_root)], "reproduction inputs")
    sample_df = pd.read_csv(sample_submission_path)

    rgb_specs, depth_specs, video_specs = required_specs_from_params(params)
    use_video = bool(video_specs)
    video_checkpoint_names = discover_video_checkpoints(video_ckpt_dir) if use_video else []
    if use_video and not video_checkpoint_names:
        raise FileNotFoundError(
            f"Video branch is enabled in metadata, but no video checkpoints were found in {video_ckpt_dir}"
        )
    if use_video and len(params.get("video_weights", [])) != len(video_checkpoint_names):
        raise ValueError(
            "Video checkpoint count does not match stored video_weights length: "
            f"{len(video_checkpoint_names)} vs {len(params.get('video_weights', []))}"
        )

    maybe_generate_caches(
        args=args,
        data_dir=data_dir,
        rgb_ckpt_dir=rgb_ckpt_dir,
        depth_ckpt_dir=depth_ckpt_dir,
        video_ckpt_dir=video_ckpt_dir,
        cache_dir=cache_dir,
        rgb_specs=rgb_specs,
        depth_specs=depth_specs,
        video_specs=video_specs,
        video_checkpoint_names=video_checkpoint_names,
        tta_count=tta_count,
    )

    library = build_targeted_library(
        sample_df=sample_df,
        cache_dir=cache_dir,
        rgb_specs=rgb_specs,
        depth_specs=depth_specs,
        video_specs=video_specs,
        video_checkpoint_names=video_checkpoint_names,
        tta_count=tta_count,
    )
    probs = run_pipeline(params, library)
    save_submission(library.ids, probs, args.output)

    print(f"Meta             : {args.meta}")
    print(f"Data dir         : {data_dir}")
    print(f"Cache dir        : {cache_dir}")
    print(f"Cache TTA count  : {tta_count}")
    print(f"RGB preset       : {params['rgb_preset']}")
    print(f"Depth preset     : {params['depth_preset']}")
    print(f"Video branch     : {bool(params.get('use_video_branch', False))}")
    print(f"Saved            : {args.output}")
    compare_with_reference(args.output, args.reference)


if __name__ == "__main__":
    main()
