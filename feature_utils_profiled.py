from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Dict, Mapping, Sequence

import numpy as np

try:
    import cv2  # type: ignore
    _HAS_CV2 = True
except Exception:  # pragma: no cover
    cv2 = None  # type: ignore
    _HAS_CV2 = False

try:
    from PIL import Image
    _HAS_PIL = True
except Exception:  # pragma: no cover
    Image = None  # type: ignore
    _HAS_PIL = False

try:
    from scipy.fft import dctn  # type: ignore
    _HAS_SCIPY_FFT = True
except Exception:  # pragma: no cover
    dctn = None  # type: ignore
    _HAS_SCIPY_FFT = False

try:
    from scipy.fftpack import dct as _dct_1d  # type: ignore
    _HAS_SCIPY_FFTPACK = True
except Exception:  # pragma: no cover
    _dct_1d = None  # type: ignore
    _HAS_SCIPY_FFTPACK = False

try:
    from scipy.stats import cauchy, pearsonr, spearmanr  # type: ignore
    _HAS_SCIPY_STATS = True
except Exception:  # pragma: no cover
    cauchy = None  # type: ignore
    pearsonr = None  # type: ignore
    spearmanr = None  # type: ignore
    _HAS_SCIPY_STATS = False



def _ts() -> str:
    return time.strftime("%H:%M:%S")


def _log_profile(enabled: bool, prefix: str, stage: str, started_at: float) -> None:
    if not enabled:
        return
    elapsed = time.perf_counter() - started_at
    head = f"[{_ts()}] [feature]"
    if prefix:
        head += f" [{prefix}]"
    print(f"{head} {stage}: {elapsed:.3f}s")

FEATURE_ORDER = [
    "gamma_real",
    "gamma_i",
    "gamma_j",
    "gamma_k",
    "delta_real",
    "delta_i",
    "delta_j",
    "delta_k",
]


def load_rgb_image(path: str | Path) -> np.ndarray:
    path = str(path)
    if _HAS_CV2:
        bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(path)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if _HAS_PIL:
        return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    raise ImportError("Нужен cv2 или PIL для чтения изображений.")


# -----------------------------
# 2D DCT
# -----------------------------

def _dct2(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    if _HAS_CV2:
        return cv2.dct(a.astype(np.float32)).astype(np.float64)
    if _HAS_SCIPY_FFT:
        return dctn(a, type=2, norm="ortho")
    if _HAS_SCIPY_FFTPACK:
        tmp = _dct_1d(a, axis=0, type=2, norm="ortho")
        return _dct_1d(tmp, axis=1, type=2, norm="ortho")
    raise ImportError("Нужен cv2 или scipy для вычисления 2D DCT.")


def _dct2_complex(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a)
    return _dct2(np.real(a)) + 1j * _dct2(np.imag(a))


# -----------------------------
# Left-QDCT decomposition (paper-oriented)
# -----------------------------

QDCT_MU = np.array([1.0, 1.0, 1.0], dtype=np.float64) / math.sqrt(3.0)


def _left_multiply_by_unit_pure_quaternion(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    d: np.ndarray,
    mu_vec: np.ndarray = QDCT_MU,
) -> Dict[str, np.ndarray]:
    mux, muy, muz = [float(v) for v in mu_vec]

    real = -(mux * b + muy * c + muz * d)
    comp_i = a * mux + (muy * d - muz * c)
    comp_j = a * muy + (muz * b - mux * d)
    comp_k = a * muz + (mux * c - muy * b)

    return {
        "real": np.asarray(real, dtype=np.float64),
        "i": np.asarray(comp_i, dtype=np.float64),
        "j": np.asarray(comp_j, dtype=np.float64),
        "k": np.asarray(comp_k, dtype=np.float64),
    }


def qdct_components(rgb_u8: np.ndarray, *, profile: bool = False, profile_prefix: str = "") -> Dict[str, np.ndarray]:
    """
    Реализация left-QDCT в форме, максимально близкой к статье:
      f = R*i + G*j + B*k = A + B*j,
      A = iR, B = G + iB,
      F = DCT(A) + DCT(B) j,
      QDCT^L = μ · F,  μ = (i+j+k)/sqrt(3).
    """
    t0 = time.perf_counter()
    rgb = np.asarray(rgb_u8, dtype=np.float64)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Ожидается RGB-изображение формы HxWx3.")

    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]
    _log_profile(profile, profile_prefix, "qdct/rgb_split", t0)

    t1 = time.perf_counter()
    A = 1j * r
    B = g + 1j * b
    _log_profile(profile, profile_prefix, "qdct/complex_pack", t1)

    t2 = time.perf_counter()
    FA = _dct2_complex(A)
    _log_profile(profile, profile_prefix, "qdct/dct_A", t2)

    t3 = time.perf_counter()
    FB = _dct2_complex(B)
    _log_profile(profile, profile_prefix, "qdct/dct_B", t3)

    t4 = time.perf_counter()
    a = np.real(FA)
    comp_b = np.imag(FA)
    comp_c = np.real(FB)
    comp_d = np.imag(FB)
    out = _left_multiply_by_unit_pure_quaternion(a, comp_b, comp_c, comp_d, QDCT_MU)
    _log_profile(profile, profile_prefix, "qdct/quaternion_compose", t4)
    return out


# -----------------------------
# Cauchy fit
# -----------------------------

CAUCHY_FIT_MAX_ITER = 2
CAUCHY_FIT_TOL = 1e-6
CAUCHY_FIT_MIN_GAMMA = 1e-9


def _sanitize_fit_input(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).ravel()
    x = x[np.isfinite(x)]
    return x


def _robust_cauchy_fit_approx(x: np.ndarray) -> tuple[float, float]:
    x = _sanitize_fit_input(x)
    if x.size == 0:
        return CAUCHY_FIT_MIN_GAMMA, 0.0
    delta = float(np.median(x))
    q25, q75 = np.percentile(x, [25.0, 75.0])
    gamma = float(max((q75 - q25) / 2.0, CAUCHY_FIT_MIN_GAMMA))
    return gamma, delta


def _cauchy_mle_em_fast(
    x: np.ndarray,
    *,
    max_iter: int = CAUCHY_FIT_MAX_ITER,
    tol: float = CAUCHY_FIT_TOL,
) -> tuple[float, float]:
    """
    Быстрая специализированная MLE-оценка параметров распределения Коши.

    Статья указывает на использование maximum likelihood estimation для
    Cauchy-модели. Здесь вместо общего и медленного scipy.stats.cauchy.fit
    применяется специализированная EM/IRLS-итерация для Student-t при nu=1,
    что эквивалентно распределению Коши.

    Это сохраняет соответствие статье по классу метода (MLE), но работает
    заметно быстрее на больших массивах QDCT-коэффициентов.
    """
    x = _sanitize_fit_input(x)
    if x.size == 0:
        return CAUCHY_FIT_MIN_GAMMA, 0.0

    # Во внутренних итерациях используем float32 для ускорения; наружу
    # возвращаются обычные float-значения.
    x32 = np.asarray(x, dtype=np.float32)
    gamma, delta = _robust_cauchy_fit_approx(x32)
    n = float(x32.size)

    for _ in range(max_iter):
        gamma = float(max(gamma, CAUCHY_FIT_MIN_GAMMA))
        g2 = gamma * gamma
        r = x32 - np.float32(delta)

        # Student-t / Cauchy weights (nu=1):
        # w_i = (nu+1)/(nu + r_i^2/gamma^2) = 2/(1 + r_i^2/gamma^2)
        w = 2.0 / (1.0 + (r * r) / g2)
        sw = float(np.sum(w, dtype=np.float64))
        if (not np.isfinite(sw)) or sw <= 0.0:
            break

        delta_new = float(np.sum(w * x32, dtype=np.float64) / sw)
        r_new = x32 - np.float32(delta_new)
        gamma2_new = float(np.sum(w * (r_new * r_new), dtype=np.float64) / n)
        gamma_new = float(math.sqrt(max(gamma2_new, CAUCHY_FIT_MIN_GAMMA ** 2)))

        if (
            abs(delta_new - delta) <= tol * max(1.0, abs(delta))
            and abs(gamma_new - gamma) <= tol * max(1.0, gamma)
        ):
            delta, gamma = delta_new, gamma_new
            break

        delta, gamma = delta_new, gamma_new

    return float(max(gamma, CAUCHY_FIT_MIN_GAMMA)), float(delta)


def fit_cauchy_params(x: np.ndarray) -> tuple[float, float]:
    x = _sanitize_fit_input(x)
    if x.size == 0:
        return CAUCHY_FIT_MIN_GAMMA, 0.0
    try:
        return _cauchy_mle_em_fast(x)
    except Exception:
        return _robust_cauchy_fit_approx(x)


# -----------------------------
# Features
# -----------------------------

def compute_feature_vector(
    image_or_path: str | Path | np.ndarray,
    *,
    profile: bool = False,
    profile_prefix: str = "",
) -> Dict[str, float]:
    total_t0 = time.perf_counter()
    if isinstance(image_or_path, (str, Path)):
        t0 = time.perf_counter()
        rgb = load_rgb_image(image_or_path)
        _log_profile(profile, profile_prefix, "load_rgb_image", t0)
    else:
        t0 = time.perf_counter()
        rgb = np.asarray(image_or_path, dtype=np.uint8)
        _log_profile(profile, profile_prefix, "asarray_rgb", t0)

    t1 = time.perf_counter()
    comps = qdct_components(rgb, profile=profile, profile_prefix=profile_prefix)
    _log_profile(profile, profile_prefix, "qdct_total", t1)

    out: Dict[str, float] = {}
    for key in ("real", "i", "j", "k"):
        tk = time.perf_counter()
        gamma, delta = fit_cauchy_params(comps[key])
        out[f"gamma_{key}"] = gamma
        out[f"delta_{key}"] = delta
        _log_profile(profile, profile_prefix, f"cauchy_fit/{key}", tk)

    _log_profile(profile, profile_prefix, "compute_feature_vector_total", total_t0)
    return out


# -----------------------------
# Feature comparisons
# -----------------------------

def safe_ratio(numerator: float, denominator: float, eps: float = 1e-9) -> float:
    if abs(denominator) < eps:
        return float("nan")
    return float(numerator / denominator)


def safe_logratio(numerator: float, denominator: float, eps: float = 1e-9) -> float:
    if denominator <= eps or numerator <= eps:
        return float("nan")
    return float(np.log(numerator / denominator))


def feature_gamma_ratios(base: Mapping[str, float], attacked: Mapping[str, float]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for suffix in ("real", "i", "j", "k"):
        out[f"ratio_gamma_{suffix}"] = safe_ratio(attacked[f"gamma_{suffix}"], base[f"gamma_{suffix}"])
        out[f"logratio_gamma_{suffix}"] = safe_logratio(attacked[f"gamma_{suffix}"], base[f"gamma_{suffix}"])
    return out


def feature_delta_ratios(base: Mapping[str, float], attacked: Mapping[str, float]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for suffix in ("real", "i", "j", "k"):
        out[f"ratio_delta_{suffix}"] = safe_ratio(attacked[f"delta_{suffix}"], base[f"delta_{suffix}"])
    return out


def aggregate_gamma_ratio_mean4(d: Mapping[str, float]) -> float:
    vals = [d[f"ratio_gamma_{suffix}"] for suffix in ("real", "i", "j", "k")]
    vals = [float(v) for v in vals if np.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")


def aggregate_gamma_logratio_mean4(d: Mapping[str, float]) -> float:
    vals = [d[f"logratio_gamma_{suffix}"] for suffix in ("real", "i", "j", "k")]
    vals = [float(v) for v in vals if np.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")


def aggregate_delta_ratio_mean4(d: Mapping[str, float]) -> float:
    vals = [d[f"ratio_delta_{suffix}"] for suffix in ("real", "i", "j", "k")]
    vals = [float(v) for v in vals if np.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")


# -----------------------------
# Correlations
# -----------------------------

def pearson_corr(x: Sequence[float], y: Sequence[float]) -> float:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(xa) & np.isfinite(ya)
    xa, ya = xa[mask], ya[mask]
    if xa.size < 2:
        return float("nan")
    if _HAS_SCIPY_STATS:
        try:
            return float(pearsonr(xa, ya)[0])
        except Exception:
            pass
    x0 = xa - xa.mean()
    y0 = ya - ya.mean()
    denom = float(np.sqrt(np.sum(x0 * x0) * np.sum(y0 * y0)))
    if denom == 0:
        return float("nan")
    return float(np.sum(x0 * y0) / denom)


def spearman_corr_value(x: Sequence[float], y: Sequence[float]) -> float:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(xa) & np.isfinite(ya)
    xa, ya = xa[mask], ya[mask]
    if xa.size < 2:
        return float("nan")
    if _HAS_SCIPY_STATS:
        try:
            return float(spearmanr(xa, ya)[0])
        except Exception:
            pass
    rx = pd_rankdata(xa)
    ry = pd_rankdata(ya)
    return pearson_corr(rx, ry)


def pd_rankdata(arr: np.ndarray) -> np.ndarray:
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, arr.size + 1, dtype=np.float64)
    uniq, inverse, counts = np.unique(arr, return_inverse=True, return_counts=True)
    if np.any(counts > 1):
        for idx, cnt in enumerate(counts):
            if cnt > 1:
                mask = inverse == idx
                ranks[mask] = ranks[mask].mean()
    return ranks
