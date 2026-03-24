#!/usr/bin/env python3
from __future__ import annotations

"""
Feature extraction for synchronization-recovery training.

Purpose
-------
Convert an attacked color image into a fixed-length numeric feature vector
that can be used by the MLP regressor to predict geometric attack parameters
(rotation / scale / translation).

Design choice
-------------
The article uses QDCT coefficients and the parameters of the Cauchy
probability density fitted to the real / i / j / k quaternion components.
The exact implementational details of QDCT are not fully specified in the
available article text, so this module implements an article-oriented,
engineering approximation that is deterministic and practical:

1. RGB image -> float image in [0, 1]
2. 2D orthonormal DCT is applied independently to R, G, B channels
3. The three DCT coefficient planes are mixed into four quaternion-like
   components using a pure unit quaternion axis mu = (i + j + k) / sqrt(3)
4. For each component, robust Cauchy location/scale parameters are estimated
   from the coefficient distribution
5. These parameters are concatenated into the final feature vector

The public interface expected by dataset_builder.py is:
    extract_cauchy_feature_vector(image) -> np.ndarray
"""

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np
from scipy.fft import dctn


EPS = 1e-12


@dataclass(frozen=True)
class CauchyParams:
    gamma: float
    delta: float


# -----------------------------
# Basic image helpers
# -----------------------------


def _ensure_rgb(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected RGB image with shape (H, W, 3), got {arr.shape}")
    return arr



def _to_float01(image: np.ndarray) -> np.ndarray:
    arr = _ensure_rgb(image).astype(np.float64, copy=False)
    if arr.size == 0:
        raise ValueError("Empty image")

    # Common cases: uint8 [0,255] or float already in [0,1]
    if arr.dtype.kind in {"u", "i"} or arr.max() > 1.0:
        arr = arr / 255.0

    return np.clip(arr, 0.0, 1.0)


# -----------------------------
# DCT / quaternion-like transform
# -----------------------------


def _dct2(channel: np.ndarray) -> np.ndarray:
    """2D orthonormal DCT-II."""
    return dctn(channel, type=2, norm="ortho")



def compute_per_channel_dct(image: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns orthonormal 2D DCT coefficient planes for R, G, B."""
    img = _to_float01(image)
    r = _dct2(img[:, :, 0])
    g = _dct2(img[:, :, 1])
    b = _dct2(img[:, :, 2])
    return r, g, b



def compute_qdct(image: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Engineering approximation of quaternion DCT component extraction.

    We first compute orthonormal 2D DCTs of R/G/B and then mix them through
    the pure unit quaternion axis mu = (i + j + k) / sqrt(3). For a pure
    quaternion q = r*i + g*j + b*k and mu = (i + j + k)/sqrt(3), the product
    q * mu gives a scalar part and a 3-vector part:

        scalar = -(r + g + b) / sqrt(3)
        vector = (q_vec x mu_vec)

    This yields four deterministic coefficient planes labelled as:
        real, i, j, k

    They are not claimed to be a byte-for-byte reproduction of the authors'
    exact QDCT implementation, but they preserve the intended structure:
    one real-like component and three imaginary components derived from the
    color image in a quaternion-oriented transform domain.
    """
    cr, cg, cb = compute_per_channel_dct(image)
    inv_sqrt3 = 1.0 / np.sqrt(3.0)

    real = -(cr + cg + cb) * inv_sqrt3
    comp_i = (cg - cb) * inv_sqrt3
    comp_j = (cb - cr) * inv_sqrt3
    comp_k = (cr - cg) * inv_sqrt3

    return {
        "real": real,
        "i": comp_i,
        "j": comp_j,
        "k": comp_k,
    }


# -----------------------------
# Cauchy parameter estimation
# -----------------------------


def _remove_dc(coeffs: np.ndarray) -> np.ndarray:
    arr = np.asarray(coeffs, dtype=np.float64).copy()
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D coefficient matrix, got {arr.shape}")
    if arr.shape[0] > 0 and arr.shape[1] > 0:
        arr[0, 0] = 0.0
    return arr



def _flatten_coeffs(coeffs: np.ndarray) -> np.ndarray:
    arr = _remove_dc(coeffs).ravel()
    if arr.size == 0:
        raise ValueError("Coefficient array is empty")
    # Keep all coefficients except exact zeros when possible.
    nonzero = arr[np.abs(arr) > EPS]
    return nonzero if nonzero.size >= 16 else arr



def fit_cauchy_params(coeffs: np.ndarray) -> CauchyParams:
    """
    Robust estimator for Cauchy parameters.

    Exact MLE for Cauchy can be slow and unstable for large-scale dataset
    generation. Here we use a robust closed-form estimator based on the known
    quantile structure of the Cauchy distribution:

        delta ~= median(x)
        gamma ~= (Q3 - Q1) / 2

    For a true Cauchy distribution, IQR = 2 * gamma.
    """
    x = _flatten_coeffs(coeffs)
    delta = float(np.median(x))
    q1, q3 = np.percentile(x, [25.0, 75.0])
    gamma = float(max((q3 - q1) / 2.0, EPS))
    return CauchyParams(gamma=gamma, delta=delta)


# -----------------------------
# Feature extraction
# -----------------------------


def extract_qdct_cauchy_params(image: np.ndarray) -> Dict[str, CauchyParams]:
    qdct = compute_qdct(image)
    return {name: fit_cauchy_params(coeffs) for name, coeffs in qdct.items()}



def extract_cauchy_feature_vector(image: np.ndarray) -> np.ndarray:
    """
    Main public entry point expected by dataset_builder.py.

    Returns feature vector of shape (8,):
        [gamma_real, delta_real,
         gamma_i,    delta_i,
         gamma_j,    delta_j,
         gamma_k,    delta_k]
    """
    params = extract_qdct_cauchy_params(image)
    feat = np.array(
        [
            params["real"].gamma,
            params["real"].delta,
            params["i"].gamma,
            params["i"].delta,
            params["j"].gamma,
            params["j"].delta,
            params["k"].gamma,
            params["k"].delta,
        ],
        dtype=np.float64,
    )
    return feat



def extract_features_batch(images: Iterable[np.ndarray]) -> np.ndarray:
    feats: List[np.ndarray] = [extract_cauchy_feature_vector(img) for img in images]
    if not feats:
        return np.empty((0, 8), dtype=np.float64)
    return np.stack(feats, axis=0)



def get_feature_names() -> List[str]:
    return [
        "gamma_real",
        "delta_real",
        "gamma_i",
        "delta_i",
        "gamma_j",
        "delta_j",
        "gamma_k",
        "delta_k",
    ]


__all__ = [
    "CauchyParams",
    "compute_per_channel_dct",
    "compute_qdct",
    "fit_cauchy_params",
    "extract_qdct_cauchy_params",
    "extract_cauchy_feature_vector",
    "extract_features_batch",
    "get_feature_names",
]
