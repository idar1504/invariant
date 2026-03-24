from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Tuple

import numpy as np


@dataclass(frozen=True)
class ChaosKey:
    """
    Секретный ключ генератора 3D-CICM.
    """
    x0: float
    y0: float
    z0: float
    a: float
    b: float
    c: float


def _safe_nonzero(value: float, eps: float = 1e-12) -> float:
    """
    Защита от деления на 0 / почти 0.
    """
    if abs(value) >= eps:
        return value
    return eps if value >= 0 else -eps


def cicm_step(x: float, y: float, z: float, a: float, b: float, c: float) -> Tuple[float, float, float]:
    """
    Один шаг 3D-CICM по формуле статьи:

        x_{i+1} = sin(21 / sin(a * y_i)) * cos(b * sec(c * z_i))
        y_{i+1} = sin(21 / sin(a * z_i)) * cos(b * sec(c * x_{i+1}))
        z_{i+1} = sin(21 / sin(a * x_{i+1})) * cos(b * sec(c * y_{i+1}))

    sec(t) = 1 / cos(t)

    Важно:
    здесь добавлена только инженерная защита от сингулярностей.
    """

    sin_ay = _safe_nonzero(math.sin(a * y))
    cos_cz = _safe_nonzero(math.cos(c * z))
    x_next = math.sin(21.0 / sin_ay) * math.cos(b * (1.0 / cos_cz))

    sin_az = _safe_nonzero(math.sin(a * z))
    cos_cx_next = _safe_nonzero(math.cos(c * x_next))
    y_next = math.sin(21.0 / sin_az) * math.cos(b * (1.0 / cos_cx_next))

    sin_ax_next = _safe_nonzero(math.sin(a * x_next))
    cos_cy_next = _safe_nonzero(math.cos(c * y_next))
    z_next = math.sin(21.0 / sin_ax_next) * math.cos(b * (1.0 / cos_cy_next))

    return x_next, y_next, z_next


def generate_cicm_sequences(
    key: ChaosKey,
    n: int,
    discard: int = 500,
    dtype=np.float64,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Генерирует три сырые хаотические последовательности X, Y, Z длины n
    после отбрасывания первых discard итераций.

    Возвращает:
        X, Y, Z  -- np.ndarray формы (n,)
    """
    if n <= 0:
        raise ValueError("n must be > 0")
    if discard < 0:
        raise ValueError("discard must be >= 0")

    total = discard + n

    x_arr = np.empty(total, dtype=dtype)
    y_arr = np.empty(total, dtype=dtype)
    z_arr = np.empty(total, dtype=dtype)

    x, y, z = key.x0, key.y0, key.z0

    for i in range(total):
        x, y, z = cicm_step(x, y, z, key.a, key.b, key.c)
        x_arr[i] = x
        y_arr[i] = y
        z_arr[i] = z

    return x_arr[discard:], y_arr[discard:], z_arr[discard:]


def to_unit_interval(seq: np.ndarray) -> np.ndarray:
    """
    Переводит последовательность из диапазона примерно [-1, 1] в [0, 1].

    Поскольку выход 3D-CICM здесь строится как произведение sin(.) и cos(.),
    такая нормировка является естественной и детерминированной.
    """
    seq = np.asarray(seq, dtype=np.float64)
    unit = (seq + 1.0) / 2.0
    return np.clip(unit, 0.0, 1.0)


def s1_to_joseph_steps(s1: np.ndarray, num_items: int, max_step: int | None = None) -> np.ndarray:
    """
    Формирует последовательность целых шагов для dynamic Joseph scrambling.

    Так как статья не задаёт точную формулу перевода S1 в интервалы Joseph,
    здесь берётся детерминированное инженерное правило:
        шаг = floor(u * max_step) + 1
    где u in [0, 1].

    Возвращает:
        steps: np.ndarray формы (num_items,), dtype=int64, значения в [1, max_step]
    """
    if num_items <= 0:
        raise ValueError("num_items must be > 0")

    if max_step is None:
        max_step = num_items

    if max_step <= 0:
        raise ValueError("max_step must be > 0")

    s1 = np.asarray(s1, dtype=np.float64)
    if s1.size < num_items:
        raise ValueError("S1 length is smaller than num_items")

    u = to_unit_interval(s1[:num_items])
    steps = np.floor(u * max_step).astype(np.int64) + 1
    steps = np.clip(steps, 1, max_step)
    return steps


def s2_to_xor_mask(s2: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    """
    Формирует двумерную бинарную хаотическую матрицу для XOR с watermark.

    Поскольку watermark в статье бинарный, здесь возвращается mask 0/1.
    """
    rows, cols = shape
    total = rows * cols
    
    s2 = np.asarray(s2, dtype=np.float64)
    if s2.size < total:
        raise ValueError("S2 length is smaller than required matrix size")

    u = to_unit_interval(s2[:total])
    mask = (u >= 0.5).astype(np.uint8).reshape(rows, cols)
    return mask


def s3_to_permutation(s3: np.ndarray, num_blocks: int) -> np.ndarray:
    """
    Формирует перестановку индексов блоков из S3.

    Так как статья говорит о случайном выборе индексов блоков, но не задаёт
    точную формулу, здесь используется стандартное детерминированное правило:
        permutation = argsort(S3[:num_blocks])

    Возвращает:
        perm: np.ndarray формы (num_blocks,), dtype=int64
    """
    if num_blocks <= 0:
        raise ValueError("num_blocks must be > 0")

    s3 = np.asarray(s3, dtype=np.float64)
    if s3.size < num_blocks:
        raise ValueError("S3 length is smaller than num_blocks")

    return np.argsort(s3[:num_blocks], kind="mergesort").astype(np.int64)


def prepare_chaotic_materials(
    key: ChaosKey,
    watermark_shape: Tuple[int, int],
    num_blocks: int,
    discard: int = 500,
) -> Dict[str, np.ndarray]:
    """
    Высокоуровневая функция: сразу генерирует всё, что нужно для пайплайна.

    Возвращает словарь:
        {
            "S1_raw": ...,
            "S2_raw": ...,
            "S3_raw": ...,
            "S1_unit": ...,
            "S2_unit": ...,
            "S3_unit": ...,
            "joseph_steps": ...,
            "xor_mask": ...,
            "block_permutation": ...,
        }
    """
    wm_h, wm_w = watermark_shape
    if wm_h <= 0 or wm_w <= 0:
        raise ValueError("watermark_shape must contain positive dimensions")

    wm_size = wm_h * wm_w
    seq_len = max(wm_size, num_blocks)

    s1_raw, s2_raw, s3_raw = generate_cicm_sequences(
        key=key,
        n=seq_len,
        discard=discard,
    )

    s1_unit = to_unit_interval(s1_raw)
    s2_unit = to_unit_interval(s2_raw)
    s3_unit = to_unit_interval(s3_raw)

    joseph_steps = s1_to_joseph_steps(s1_raw, num_items=wm_size, max_step=wm_size)
    xor_mask = s2_to_xor_mask(s2_raw, shape=watermark_shape)
    block_permutation = s3_to_permutation(s3_raw, num_blocks=num_blocks)

    return {
        "S1_raw": s1_raw,
        "S2_raw": s2_raw,
        "S3_raw": s3_raw,
        "S1_unit": s1_unit,
        "S2_unit": s2_unit,
        "S3_unit": s3_unit,
        "joseph_steps": joseph_steps,
        "xor_mask": xor_mask,
        "block_permutation": block_permutation,
    }