#!/usr/bin/env python3
from __future__ import annotations

"""
Geometric attacks and inverse correction for the watermarking pipeline.

Design choices:
- fixed output canvas size (same as input)
- attack order: scale -> rotate -> translate, all around image center
- affine transform implemented through PIL only (no extra deps)
- same code path is used both for attack and for inverse correction

The module is intentionally independent from the sync-recovery model.
It is the correct next step before QDCT/Cauchy/MLP.
"""

from dataclasses import dataclass
from typing import Dict, Tuple
import json
import math
import random

import numpy as np
from PIL import Image


# -----------------------------
# Matrix helpers
# -----------------------------

def _t(tx: float, ty: float) -> np.ndarray:
    return np.array([[1.0, 0.0, tx], [0.0, 1.0, ty], [0.0, 0.0, 1.0]], dtype=np.float64)


def _s(scale: float) -> np.ndarray:
    return np.array([[scale, 0.0, 0.0], [0.0, scale, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _r(theta_deg: float) -> np.ndarray:
    theta = math.radians(theta_deg)
    c = math.cos(theta)
    s = math.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def image_center(width: int, height: int) -> Tuple[float, float]:
    # pixel-center convention compatible with PIL affine usage
    return (width - 1) / 2.0, (height - 1) / 2.0


@dataclass(frozen=True)
class AttackParams:
    theta: float = 0.0
    scale: float = 1.0
    tx: float = 0.0
    ty: float = 0.0

    def as_dict(self) -> Dict[str, float]:
        return {
            "theta": float(self.theta),
            "scale": float(self.scale),
            "tx": float(self.tx),
            "ty": float(self.ty),
        }


@dataclass
class AttackResult:
    image: np.ndarray
    params: AttackParams
    forward_matrix: np.ndarray
    inverse_matrix: np.ndarray

    def save_metadata(self, path: str) -> None:
        payload = {
            "params": self.params.as_dict(),
            "forward_matrix": self.forward_matrix.tolist(),
            "inverse_matrix": self.inverse_matrix.tolist(),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)


# -----------------------------
# PIL affine bridge
# -----------------------------

def _pil_resample(mode: str):
    mode = mode.lower()
    if mode == "nearest":
        return Image.Resampling.NEAREST
    if mode == "bilinear":
        return Image.Resampling.BILINEAR
    if mode == "bicubic":
        return Image.Resampling.BICUBIC
    raise ValueError("interpolation must be one of: nearest, bilinear, bicubic")


def _as_pil(rgb: np.ndarray) -> Image.Image:
    arr = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _from_pil(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGB"), dtype=np.uint8)


def apply_affine_from_forward_matrix(
    rgb: np.ndarray,
    forward_matrix: np.ndarray,
    interpolation: str = "bilinear",
    fill: int | Tuple[int, int, int] = 0,
) -> np.ndarray:
    """
    Apply affine transform given as source->destination homogeneous matrix.

    PIL expects inverse mapping: output -> input.
    Therefore we invert forward_matrix internally.
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected RGB image with shape HxWx3.")

    h, w = rgb.shape[:2]
    inv = np.linalg.inv(forward_matrix)
    coeffs = (
        float(inv[0, 0]), float(inv[0, 1]), float(inv[0, 2]),
        float(inv[1, 0]), float(inv[1, 1]), float(inv[1, 2]),
    )

    pil_img = _as_pil(rgb)
    affine_enum = getattr(Image, "Transform", None)
    method = affine_enum.AFFINE if affine_enum is not None else Image.AFFINE
    out = pil_img.transform(
        (w, h),
        method,
        data=coeffs,
        resample=_pil_resample(interpolation),
        fillcolor=fill,
    )
    return _from_pil(out)


# -----------------------------
# Forward / inverse attack matrices
# -----------------------------

def build_attack_forward_matrix(
    width: int,
    height: int,
    theta: float = 0.0,
    scale: float = 1.0,
    tx: float = 0.0,
    ty: float = 0.0,
) -> np.ndarray:
    cx, cy = image_center(width, height)
    center = _t(cx, cy)
    center_inv = _t(-cx, -cy)

    # Order is fixed and should stay frozen for the dataset / model:
    #   scale around center -> rotate around center -> translate
    forward = _t(tx, ty) @ center @ _r(theta) @ _s(scale) @ center_inv
    return forward.astype(np.float64)


# -----------------------------
# Public attack API
# -----------------------------

def apply_rotation(
    rgb: np.ndarray,
    theta: float,
    interpolation: str = "bilinear",
    fill: int | Tuple[int, int, int] = 0,
) -> AttackResult:
    h, w = rgb.shape[:2]
    fwd = build_attack_forward_matrix(w, h, theta=theta, scale=1.0, tx=0.0, ty=0.0)
    attacked = apply_affine_from_forward_matrix(rgb, fwd, interpolation=interpolation, fill=fill)
    return AttackResult(attacked, AttackParams(theta=theta, scale=1.0, tx=0.0, ty=0.0), fwd, np.linalg.inv(fwd))



def apply_scaling(
    rgb: np.ndarray,
    scale: float,
    interpolation: str = "bilinear",
    fill: int | Tuple[int, int, int] = 0,
) -> AttackResult:
    h, w = rgb.shape[:2]
    fwd = build_attack_forward_matrix(w, h, theta=0.0, scale=scale, tx=0.0, ty=0.0)
    attacked = apply_affine_from_forward_matrix(rgb, fwd, interpolation=interpolation, fill=fill)
    return AttackResult(attacked, AttackParams(theta=0.0, scale=scale, tx=0.0, ty=0.0), fwd, np.linalg.inv(fwd))



def apply_translation(
    rgb: np.ndarray,
    tx: float,
    ty: float,
    interpolation: str = "bilinear",
    fill: int | Tuple[int, int, int] = 0,
) -> AttackResult:
    h, w = rgb.shape[:2]
    fwd = build_attack_forward_matrix(w, h, theta=0.0, scale=1.0, tx=tx, ty=ty)
    attacked = apply_affine_from_forward_matrix(rgb, fwd, interpolation=interpolation, fill=fill)
    return AttackResult(attacked, AttackParams(theta=0.0, scale=1.0, tx=tx, ty=ty), fwd, np.linalg.inv(fwd))



def apply_geometric_attack(
    rgb: np.ndarray,
    theta: float = 0.0,
    scale: float = 1.0,
    tx: float = 0.0,
    ty: float = 0.0,
    interpolation: str = "bilinear",
    fill: int | Tuple[int, int, int] = 0,
) -> AttackResult:
    h, w = rgb.shape[:2]
    params = AttackParams(theta=theta, scale=scale, tx=tx, ty=ty)
    fwd = build_attack_forward_matrix(w, h, theta=theta, scale=scale, tx=tx, ty=ty)
    attacked = apply_affine_from_forward_matrix(rgb, fwd, interpolation=interpolation, fill=fill)
    return AttackResult(attacked, params, fwd, np.linalg.inv(fwd))



def invert_geometric_attack(
    attacked_rgb: np.ndarray,
    theta: float,
    scale: float,
    tx: float,
    ty: float,
    interpolation: str = "bilinear",
    fill: int | Tuple[int, int, int] = 0,
) -> AttackResult:
    h, w = attacked_rgb.shape[:2]
    fwd = build_attack_forward_matrix(w, h, theta=theta, scale=scale, tx=tx, ty=ty)
    inv_fwd = np.linalg.inv(fwd)
    restored = apply_affine_from_forward_matrix(attacked_rgb, inv_fwd, interpolation=interpolation, fill=fill)
    return AttackResult(restored, AttackParams(theta=theta, scale=scale, tx=tx, ty=ty), inv_fwd, fwd)


# -----------------------------
# Sampling for later dataset generation
# -----------------------------

def sample_attack_params(
    rotation_range: Tuple[float, float] = (-8.0, 8.0),
    scale_range: Tuple[float, float] = (0.97, 1.03),
    tx_range: Tuple[float, float] = (-8.0, 8.0),
    ty_range: Tuple[float, float] = (-8.0, 8.0),
    rng: random.Random | None = None,
) -> AttackParams:
    rng = rng or random.Random()
    return AttackParams(
        theta=rng.uniform(*rotation_range),
        scale=rng.uniform(*scale_range),
        tx=rng.uniform(*tx_range),
        ty=rng.uniform(*ty_range),
    )


__all__ = [
    "AttackParams",
    "AttackResult",
    "apply_rotation",
    "apply_scaling",
    "apply_translation",
    "apply_geometric_attack",
    "invert_geometric_attack",
    "sample_attack_params",
    "build_attack_forward_matrix",
    "apply_affine_from_forward_matrix",
]
