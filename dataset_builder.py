#!/usr/bin/env python3
from __future__ import annotations

"""
Synthetic dataset builder for synchronization-recovery training.

What it does:
1. embeds the watermark into each cover image using the current working pipeline (main.py)
2. generates random geometric attacks with known ground-truth parameters
3. saves attacked images + metadata
4. optionally computes feature vectors if features.py is available
5. writes train/val/test splits *by cover image* to reduce leakage

Expected project layout (same folder):
- main.py        -> current watermarking implementation
- chaos.py       -> chaotic sequence implementation used by main.py
- attacks.py     -> geometric attacks module
- optional: features.py with function extract_cauchy_feature_vector(image)

Outputs:
- <outdir>/samples/<sample_id>/attacked.png
- <outdir>/samples/<sample_id>/metadata.json
- <outdir>/dataset_records.csv
- <outdir>/manifest.json
- optional:
  - <outdir>/features.npz
  - <outdir>/feature_records.csv
"""

import argparse
import csv
import importlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

import main as wm
from attacks import AttackParams, apply_geometric_attack, sample_attack_params


# -----------------------------
# Data classes
# -----------------------------

@dataclass(frozen=True)
class SplitConfig:
    train: float = 0.7
    val: float = 0.15
    test: float = 0.15

    def validate(self) -> None:
        s = self.train + self.val + self.test
        if not math.isclose(s, 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(f"Split ratios must sum to 1.0, got {s}")
        if min(self.train, self.val, self.test) < 0:
            raise ValueError("Split ratios must be non-negative.")


@dataclass(frozen=True)
class DatasetConfig:
    watermark_path: Path
    cover_dir: Path
    outdir: Path
    attacks_per_cover: int
    rotation_range: Tuple[float, float]
    scale_range: Tuple[float, float]
    tx_range: Tuple[float, float]
    ty_range: Tuple[float, float]
    interpolation: str
    fill: int
    threshold: int
    delta: float
    passes: int
    chaos_discard: int
    x0: float
    y0: float
    z0: float
    a: float
    b: float
    c: float
    u_mode: str
    max_cell_jumps: int
    sort_singular_values: bool
    split: SplitConfig
    seed: int
    save_attacked_images: bool
    save_stego_reference: bool
    save_cover_reference: bool
    compute_features: bool


# -----------------------------
# Utility helpers
# -----------------------------


def list_images(folder: Path) -> List[Path]:
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
    files = sorted([p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts])
    if not files:
        raise FileNotFoundError(f"No images found in {folder}")
    return files



def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)



def save_json(path: Path, obj: Dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)



def save_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)



def maybe_import_feature_extractor() -> Optional[Callable[[np.ndarray], np.ndarray]]:
    try:
        features_mod = importlib.import_module("features")
    except Exception:
        return None

    fn = getattr(features_mod, "extract_cauchy_feature_vector", None)
    if fn is None or not callable(fn):
        return None
    return fn



def build_cover_splits(cover_paths: Sequence[Path], split_cfg: SplitConfig, seed: int) -> Dict[str, str]:
    split_cfg.validate()
    names = [p.name for p in cover_paths]
    rng = random.Random(seed)
    rng.shuffle(names)

    n = len(names)
    n_train = int(round(n * split_cfg.train))
    n_val = int(round(n * split_cfg.val))
    # keep the total exact
    if n_train + n_val > n:
        n_val = max(0, n - n_train)
    n_test = n - n_train - n_val

    train_names = set(names[:n_train])
    val_names = set(names[n_train:n_train + n_val])
    test_names = set(names[n_train + n_val:n_train + n_val + n_test])

    # guard against empty buckets on tiny datasets
    if n >= 3:
        if not train_names:
            train_names.add(names[0])
            test_names.discard(names[0])
        if not val_names:
            val_names.add(names[min(1, n - 1)])
            if names[min(1, n - 1)] in train_names:
                train_names.discard(names[min(1, n - 1)])
        if not test_names:
            candidate = names[-1]
            test_names.add(candidate)
            train_names.discard(candidate)
            val_names.discard(candidate)

    mapping: Dict[str, str] = {}
    for name in names:
        if name in train_names:
            mapping[name] = "train"
        elif name in val_names:
            mapping[name] = "val"
        else:
            mapping[name] = "test"
    return mapping



def load_and_prepare_watermark(path: Path, threshold: int) -> np.ndarray:
    return wm.preprocess_watermark(path, size=(32, 32), threshold=threshold)



def build_chaos_key(cfg: DatasetConfig):
    return wm.ChaosKey(x0=cfg.x0, y0=cfg.y0, z0=cfg.z0, a=cfg.a, b=cfg.b, c=cfg.c)



def build_stego_for_cover(cover_path: Path, wm_bits: np.ndarray, cfg: DatasetConfig):
    cover_rgb = wm.load_rgb_image(cover_path)
    chaos_key = build_chaos_key(cfg)
    return wm.embed_watermark(
        cover_rgb=cover_rgb,
        wm_bits=wm_bits,
        chaos_key=chaos_key,
        chaos_discard=cfg.chaos_discard,
        delta=cfg.delta,
        u_mode=cfg.u_mode,
        sort_descending=cfg.sort_singular_values,
        max_cell_jumps=max(0, cfg.max_cell_jumps),
        passes=max(1, cfg.passes),
    ), cover_rgb



def sample_params(rng: random.Random, cfg: DatasetConfig) -> AttackParams:
    return sample_attack_params(
        rotation_range=cfg.rotation_range,
        scale_range=cfg.scale_range,
        tx_range=cfg.tx_range,
        ty_range=cfg.ty_range,
        rng=rng,
    )



def _relative_or_name(path: Optional[Path], base: Path) -> str:
    if path is None:
        return ""
    try:
        return str(path.relative_to(base))
    except Exception:
        return str(path)


# -----------------------------
# Core dataset builder
# -----------------------------


def build_dataset(cfg: DatasetConfig) -> None:
    ensure_dir(cfg.outdir)
    samples_dir = cfg.outdir / "samples"
    ensure_dir(samples_dir)

    cover_paths = list_images(cfg.cover_dir)
    cover_split = build_cover_splits(cover_paths, cfg.split, cfg.seed)
    wm_bits = load_and_prepare_watermark(cfg.watermark_path, cfg.threshold)

    feature_extractor = maybe_import_feature_extractor() if cfg.compute_features else None
    if cfg.compute_features and feature_extractor is None:
        raise ImportError(
            "compute_features=True, but features.py with callable extract_cauchy_feature_vector(image) was not found."
        )

    rng = random.Random(cfg.seed)
    np.random.seed(cfg.seed)

    records: List[Dict[str, object]] = []
    feature_rows: List[Dict[str, object]] = []
    feature_vectors: List[np.ndarray] = []
    targets: List[np.ndarray] = []

    sample_id = 0

    # Save global references once
    wm.save_gray_image(cfg.outdir / "watermark_reference.png", wm_bits * 255)

    for cover_idx, cover_path in enumerate(cover_paths):
        embed_result, cover_rgb = build_stego_for_cover(cover_path, wm_bits, cfg)
        split_name = cover_split[cover_path.name]

        cover_ref_path: Optional[Path] = None
        stego_ref_path: Optional[Path] = None
        if cfg.save_cover_reference:
            cover_ref_path = cfg.outdir / f"cover_{cover_idx:04d}_{cover_path.stem}.png"
            wm.save_rgb_image(cover_ref_path, cover_rgb)
        if cfg.save_stego_reference:
            stego_ref_path = cfg.outdir / f"stego_{cover_idx:04d}_{cover_path.stem}.png"
            wm.save_rgb_image(stego_ref_path, embed_result.stego_rgb_u8)

        for j in range(cfg.attacks_per_cover):
            params = sample_params(rng, cfg)
            attacked = apply_geometric_attack(
                embed_result.stego_rgb_u8,
                theta=params.theta,
                scale=params.scale,
                tx=params.tx,
                ty=params.ty,
                interpolation=cfg.interpolation,
                fill=cfg.fill,
            )

            sample_dir = samples_dir / f"sample_{sample_id:06d}"
            ensure_dir(sample_dir)

            attacked_path: Optional[Path] = None
            if cfg.save_attacked_images:
                attacked_path = sample_dir / "attacked.png"
                wm.save_rgb_image(attacked_path, attacked.image)

            sample_meta = {
                "sample_id": sample_id,
                "cover_index": cover_idx,
                "cover_name": cover_path.name,
                "cover_stem": cover_path.stem,
                "split": split_name,
                "watermark_name": cfg.watermark_path.name,
                "theta": float(params.theta),
                "scale": float(params.scale),
                "tx": float(params.tx),
                "ty": float(params.ty),
                "interpolation": cfg.interpolation,
                "fill": int(cfg.fill),
                "cover_reference": _relative_or_name(cover_ref_path, cfg.outdir),
                "stego_reference": _relative_or_name(stego_ref_path, cfg.outdir),
                "attacked_path": _relative_or_name(attacked_path, cfg.outdir),
                "width": int(attacked.image.shape[1]),
                "height": int(attacked.image.shape[0]),
            }
            save_json(sample_dir / "metadata.json", sample_meta)

            row: Dict[str, object] = dict(sample_meta)
            row.update({
                "sample_dir": _relative_or_name(sample_dir, cfg.outdir),
            })
            records.append(row)

            if feature_extractor is not None:
                feat = np.asarray(feature_extractor(attacked.image), dtype=np.float64).ravel()
                target = np.array([params.theta, params.scale, params.tx, params.ty], dtype=np.float64)
                feature_vectors.append(feat)
                targets.append(target)

                feature_row = dict(row)
                feature_row["feature_dim"] = int(feat.size)
                feature_rows.append(feature_row)

            sample_id += 1

    # Save records / manifest
    save_csv(cfg.outdir / "dataset_records.csv", records)

    manifest = {
        "num_covers": len(cover_paths),
        "attacks_per_cover": cfg.attacks_per_cover,
        "num_samples": len(records),
        "watermark": cfg.watermark_path.name,
        "cover_dir": str(cfg.cover_dir),
        "splits": {"train": cfg.split.train, "val": cfg.split.val, "test": cfg.split.test},
        "attack_ranges": {
            "rotation_deg": list(cfg.rotation_range),
            "scale": list(cfg.scale_range),
            "tx": list(cfg.tx_range),
            "ty": list(cfg.ty_range),
        },
        "embedding": {
            "delta": cfg.delta,
            "passes": cfg.passes,
            "u_mode": cfg.u_mode,
            "max_cell_jumps": cfg.max_cell_jumps,
            "chaos_discard": cfg.chaos_discard,
            "sort_singular_values": cfg.sort_singular_values,
        },
        "chaos_key": {
            "x0": cfg.x0,
            "y0": cfg.y0,
            "z0": cfg.z0,
            "a": cfg.a,
            "b": cfg.b,
            "c": cfg.c,
        },
        "interpolation": cfg.interpolation,
        "fill": cfg.fill,
        "compute_features": bool(feature_extractor is not None),
        "seed": cfg.seed,
    }
    save_json(cfg.outdir / "manifest.json", manifest)

    if feature_vectors:
        X = np.stack(feature_vectors, axis=0)
        y = np.stack(targets, axis=0)
        np.savez_compressed(
            cfg.outdir / "features.npz",
            X=X,
            y=y,
        )
        save_csv(cfg.outdir / "feature_records.csv", feature_rows)


# -----------------------------
# CLI
# -----------------------------


def parse_args() -> DatasetConfig:
    parser = argparse.ArgumentParser(description="Build synthetic dataset for sync-recovery training")
    parser.add_argument("--cover-dir", type=str, default="data/cover")
    parser.add_argument("--watermark", type=str, default="data/hse.png")
    parser.add_argument("--outdir", type=str, default="data/generated/sync_dataset")

    parser.add_argument("--attacks-per-cover", type=int, default=100)
    parser.add_argument("--rot-min", type=float, default=-8.0)
    parser.add_argument("--rot-max", type=float, default=8.0)
    parser.add_argument("--scale-min", type=float, default=0.97)
    parser.add_argument("--scale-max", type=float, default=1.03)
    parser.add_argument("--tx-min", type=float, default=-8.0)
    parser.add_argument("--tx-max", type=float, default=8.0)
    parser.add_argument("--ty-min", type=float, default=-8.0)
    parser.add_argument("--ty-max", type=float, default=8.0)
    parser.add_argument("--interpolation", type=str, default="bilinear", choices=["nearest", "bilinear", "bicubic"])
    parser.add_argument("--fill", type=int, default=0)

    parser.add_argument("--threshold", type=int, default=128)
    parser.add_argument("--delta", type=float, default=120.0)
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--chaos-discard", type=int, default=500)
    parser.add_argument("--x0", type=float, default=1.0)
    parser.add_argument("--y0", type=float, default=1.0)
    parser.add_argument("--z0", type=float, default=1.0)
    parser.add_argument("--a", type=float, default=15.0)
    parser.add_argument("--b", type=float, default=15.0)
    parser.add_argument("--c", type=float, default=15.0)
    parser.add_argument("--u-mode", type=str, default="s1", choices=["mean", "s1"])
    parser.add_argument("--max-cell-jumps", type=int, default=2)
    parser.add_argument("--no-sort-singular-values", action="store_true")

    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--no-save-attacked-images", action="store_true")
    parser.add_argument("--save-stego-reference", action="store_true")
    parser.add_argument("--save-cover-reference", action="store_true")
    parser.add_argument("--compute-features", action="store_true")

    args = parser.parse_args()

    return DatasetConfig(
        watermark_path=Path(args.watermark),
        cover_dir=Path(args.cover_dir),
        outdir=Path(args.outdir),
        attacks_per_cover=int(args.attacks_per_cover),
        rotation_range=(float(args.rot_min), float(args.rot_max)),
        scale_range=(float(args.scale_min), float(args.scale_max)),
        tx_range=(float(args.tx_min), float(args.tx_max)),
        ty_range=(float(args.ty_min), float(args.ty_max)),
        interpolation=args.interpolation,
        fill=int(args.fill),
        threshold=int(args.threshold),
        delta=float(args.delta),
        passes=int(args.passes),
        chaos_discard=int(args.chaos_discard),
        x0=float(args.x0),
        y0=float(args.y0),
        z0=float(args.z0),
        a=float(args.a),
        b=float(args.b),
        c=float(args.c),
        u_mode=args.u_mode,
        max_cell_jumps=int(args.max_cell_jumps),
        sort_singular_values=not args.no_sort_singular_values,
        split=SplitConfig(train=float(args.train_ratio), val=float(args.val_ratio), test=float(args.test_ratio)),
        seed=int(args.seed),
        save_attacked_images=not args.no_save_attacked_images,
        save_stego_reference=bool(args.save_stego_reference),
        save_cover_reference=bool(args.save_cover_reference),
        compute_features=bool(args.compute_features),
    )



def main() -> None:
    cfg = parse_args()
    build_dataset(cfg)
    print("Dataset build complete.")
    print(f"Output: {cfg.outdir}")
    print(f"Cover dir: {cfg.cover_dir}")
    print(f"Watermark: {cfg.watermark_path}")
    print(f"Attacks per cover: {cfg.attacks_per_cover}")
    print(f"Features computed: {cfg.compute_features}")


if __name__ == "__main__":
    main()
