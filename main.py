#!/usr/bin/env python3
"""
Watermark embed/extract demo with 3D-CICM chaotic materials integrated.

Compared with v2, this version adds the three chaotic sequences from chaos.py:
- S1 -> dynamic Joseph scrambling of the binary watermark (engineering approximation)
- S2 -> XOR mask over the scrambled watermark
- S3 -> block permutation for embedding/extraction order

Still omitted relative to the full paper:
- geometric attacks
- synchronization recovery
- QDCT/MLP stage

Important implementation note:
The paper does not fully specify how S1/S2/S3 are discretized into Joseph steps,
XOR mask, and block permutation. This script follows the deterministic rules
implemented in the user-provided chaos.py.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image

from chaos import ChaosKey, prepare_chaotic_materials


# -----------------------------
# Image I/O and preprocessing
# -----------------------------

def load_rgb_image(path: str | Path) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    return np.asarray(img, dtype=np.uint8)


def save_rgb_image(path: str | Path, arr: np.ndarray) -> None:
    arr_u8 = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
    Image.fromarray(arr_u8, mode="RGB").save(path)


def save_gray_image(path: str | Path, arr: np.ndarray) -> None:
    arr_u8 = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
    Image.fromarray(arr_u8, mode="L").save(path)


def rgb_to_ycbcr(rgb: np.ndarray) -> np.ndarray:
    rgb_f = rgb.astype(np.float64)
    r = rgb_f[..., 0]
    g = rgb_f[..., 1]
    b = rgb_f[..., 2]

    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    return np.stack([y, cb, cr], axis=-1)


def ycbcr_to_rgb(ycbcr: np.ndarray) -> np.ndarray:
    y = ycbcr[..., 0]
    cb = ycbcr[..., 1] - 128.0
    cr = ycbcr[..., 2] - 128.0

    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb
    return np.stack([r, g, b], axis=-1)


def preprocess_watermark(
    path: str | Path,
    size: Tuple[int, int] = (32, 32),
    threshold: int = 128,
) -> np.ndarray:
    img = Image.open(path).convert("L").resize(size, Image.Resampling.LANCZOS)
    arr = np.asarray(img, dtype=np.uint8)
    return (arr >= threshold).astype(np.uint8)


# -----------------------------
# DTCWT helpers (lazy import)
# -----------------------------

def _import_dtcwt():
    try:
        from dtcwt.numpy import Transform2d  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise ImportError(
            "Package 'dtcwt' is required. Install it, e.g. pip install dtcwt"
        ) from exc
    return Transform2d


def get_dtcwt_transform():
    Transform2d = _import_dtcwt()
    return Transform2d()


def clone_pyramid_with_new_lowpass(pyr, new_lowpass: np.ndarray):
    try:
        pyr.lowpass = new_lowpass
        return pyr
    except Exception:
        pass

    try:
        from dtcwt.numpy import Pyramid  # type: ignore
        return Pyramid(new_lowpass, pyr.highpasses, getattr(pyr, "scales", None))
    except Exception:
        pass

    try:
        from dtcwt import Pyramid  # type: ignore
        return Pyramid(new_lowpass, pyr.highpasses, getattr(pyr, "scales", None))
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "Could not create modified DTCWT pyramid. Adjust clone_pyramid_with_new_lowpass()."
        ) from exc


def dtcwt_forward_lowpass(y_channel: np.ndarray):
    transform = get_dtcwt_transform()
    pyr = transform.forward(y_channel.astype(np.float64), nlevels=1)
    lowpass = np.asarray(pyr.lowpass, dtype=np.float64)
    return transform, pyr, lowpass


def dtcwt_inverse_with_lowpass(transform, pyr, lowpass_mod: np.ndarray) -> np.ndarray:
    pyr_mod = clone_pyramid_with_new_lowpass(pyr, lowpass_mod)
    y_rec = transform.inverse(pyr_mod)
    return np.asarray(y_rec, dtype=np.float64)


# -----------------------------
# ROI / block helpers
# -----------------------------

def central_roi_slice(shape_hw: Tuple[int, int], roi_size: int = 256) -> Tuple[slice, slice]:
    h, w = shape_hw
    if h < roi_size or w < roi_size:
        raise ValueError(
            f"Lowpass size {shape_hw} is smaller than required ROI {roi_size}x{roi_size}."
        )
    top = (h - roi_size) // 2
    left = (w - roi_size) // 2
    return slice(top, top + roi_size), slice(left, left + roi_size)


def iter_blocks_row_major(arr: np.ndarray, block_size: int = 8):
    h, w = arr.shape
    if h % block_size != 0 or w % block_size != 0:
        raise ValueError("ROI dimensions must be divisible by block size.")
    for i in range(0, h, block_size):
        for j in range(0, w, block_size):
            yield i, j, arr[i:i + block_size, j:j + block_size]


def blocks_to_list(arr: np.ndarray, block_size: int = 8) -> List[np.ndarray]:
    return [block.copy() for _, _, block in iter_blocks_row_major(arr, block_size)]


def put_blocks_from_list(arr: np.ndarray, blocks: Sequence[np.ndarray], block_size: int = 8) -> np.ndarray:
    out = arr.copy()
    idx = 0
    for i, j, _ in iter_blocks_row_major(out, block_size):
        out[i:i + block_size, j:j + block_size] = blocks[idx]
        idx += 1
    if idx != len(blocks):
        raise ValueError("Number of blocks does not match ROI layout.")
    return out


# -----------------------------
# Chaotic watermark transforms
# -----------------------------

def joseph_permutation_from_steps(steps: np.ndarray) -> np.ndarray:
    """
    Build a deterministic permutation from per-position Joseph steps.

    Engineering choice:
    dynamic Josephus elimination with varying step at each iteration.
    For wm_size=1024 this is fast enough and perfectly invertible.
    """
    steps = np.asarray(steps, dtype=np.int64).ravel()
    n = int(steps.size)
    remaining = list(range(n))
    perm = np.empty(n, dtype=np.int64)
    pos = 0

    for t in range(n):
        step = int(steps[t])
        pos = (pos + step - 1) % len(remaining)
        perm[t] = remaining.pop(pos)
    return perm


def scramble_bits_dynamic_joseph(bits: np.ndarray, steps: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    flat = bits.astype(np.uint8).ravel()
    perm = joseph_permutation_from_steps(steps)
    scrambled = flat[perm]
    return scrambled.reshape(bits.shape), perm


def inverse_scramble_bits_dynamic_joseph(scrambled_bits: np.ndarray, perm: np.ndarray) -> np.ndarray:
    flat = scrambled_bits.astype(np.uint8).ravel()
    out = np.empty_like(flat)
    out[perm] = flat
    return out.reshape(scrambled_bits.shape)


def xor_bits(bits: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.bitwise_xor(bits.astype(np.uint8), mask.astype(np.uint8)).astype(np.uint8)


# -----------------------------
# STDM / SVD core
# -----------------------------

def projection_vector(dim: int = 8, mode: str = "mean") -> np.ndarray:
    if mode == "mean":
        u = np.ones(dim, dtype=np.float64)
        u /= np.linalg.norm(u)
        return u
    if mode == "s1":
        u = np.zeros(dim, dtype=np.float64)
        u[0] = 1.0
        return u
    raise ValueError("u_mode must be 'mean' or 's1'.")


def dither_for_bit(bit: int, delta: float) -> float:
    if bit not in (0, 1):
        raise ValueError("Bit must be 0 or 1.")
    return (delta / 4.0) if bit == 0 else -(delta / 4.0)


def stdm_embed_projection(x_tilde: float, bit: int, delta: float) -> float:
    d = dither_for_bit(bit, delta)
    w = x_tilde + d
    return float(delta * np.round(w / delta) - d)


def stdm_candidate_projection_offsets(max_cell_jumps: int) -> List[int]:
    offsets = [0]
    for k in range(1, max_cell_jumps + 1):
        offsets.extend([-k, k])
    return offsets


def stdm_extract_distances(e: float, delta: float) -> Tuple[float, float, float, float]:
    d0 = dither_for_bit(0, delta)
    d1 = dither_for_bit(1, delta)
    w0 = delta * np.round((e + d0) / delta) - d0
    w1 = delta * np.round((e + d1) / delta) - d1
    return float(w0), float(w1), float(abs(w0 - e)), float(abs(w1 - e))


def stdm_extract_bit(e: float, delta: float) -> int:
    _, _, dist0, dist1 = stdm_extract_distances(e, delta)
    return 0 if dist0 <= dist1 else 1


def enforce_valid_singular_values(y: np.ndarray, sort_descending: bool = True) -> np.ndarray:
    y = np.maximum(y.astype(np.float64), 1e-8)
    if sort_descending:
        y = np.sort(y)[::-1]
    return y


def extract_bit_from_block(block: np.ndarray, delta: float, u: np.ndarray) -> int:
    _, s, _ = np.linalg.svd(block.astype(np.float64), full_matrices=True)
    e = float(np.dot(s.astype(np.float64), u))
    return stdm_extract_bit(e, delta)


def _candidate_block_from_target_projection(
    block_f: np.ndarray,
    U: np.ndarray,
    s: np.ndarray,
    Vt: np.ndarray,
    x_tilde: float,
    target_projection: float,
    u: np.ndarray,
    sort_descending: bool,
) -> np.ndarray:
    y = s.astype(np.float64) + (target_projection - x_tilde) * u
    y = enforce_valid_singular_values(y, sort_descending=sort_descending)
    return U @ np.diag(y) @ Vt


def modify_block_with_bit(
    block: np.ndarray,
    bit: int,
    delta: float,
    u: np.ndarray,
    sort_descending: bool = True,
    max_cell_jumps: int = 2,
) -> np.ndarray:
    block_f = block.astype(np.float64)
    U, s, Vt = np.linalg.svd(block_f, full_matrices=True)

    x = s.astype(np.float64)
    x_tilde = float(np.dot(x, u))
    base_target = stdm_embed_projection(x_tilde, bit, delta)

    best_success = None
    best_success_score = None
    best_any = None
    best_any_score = None

    for cell_offset in stdm_candidate_projection_offsets(max_cell_jumps):
        target_projection = base_target + cell_offset * delta
        candidate_block = _candidate_block_from_target_projection(
            block_f=block_f,
            U=U,
            s=x,
            Vt=Vt,
            x_tilde=x_tilde,
            target_projection=target_projection,
            u=u,
            sort_descending=sort_descending,
        )

        decoded_bit = extract_bit_from_block(candidate_block, delta, u)
        distortion = float(np.mean((candidate_block - block_f) ** 2))
        _, s2, _ = np.linalg.svd(candidate_block, full_matrices=True)
        e2 = float(np.dot(s2.astype(np.float64), u))
        projection_error = abs(e2 - target_projection)
        score = (distortion, projection_error, abs(cell_offset))

        if decoded_bit == bit:
            if best_success is None or score < best_success_score:
                best_success = candidate_block
                best_success_score = score

        if best_any is None or score < best_any_score:
            best_any = candidate_block
            best_any_score = score

    if best_success is not None:
        return best_success
    return best_any


# -----------------------------
# Metrics
# -----------------------------

def bit_accuracy(a: np.ndarray, b: np.ndarray) -> float:
    a1 = a.astype(np.uint8).ravel()
    b1 = b.astype(np.uint8).ravel()
    if a1.shape != b1.shape:
        raise ValueError("Bit arrays must have the same shape.")
    return float(np.mean(a1 == b1))


def ber(a: np.ndarray, b: np.ndarray) -> float:
    return 1.0 - bit_accuracy(a, b)


def nc(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = math.sqrt(float(np.sum(af * af)) * float(np.sum(bf * bf)))
    if denom == 0:
        return 0.0
    return float(np.sum(af * bf) / denom)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64)
    bf = b.astype(np.float64)
    mse = float(np.mean((af - bf) ** 2))
    if mse == 0.0:
        return float("inf")
    return 10.0 * math.log10((255.0 ** 2) / mse)


def metrics_dict(ref_bits: np.ndarray, ext_bits: np.ndarray, cover_rgb: np.ndarray, stego_rgb: np.ndarray) -> Dict[str, float]:
    return {
        "accuracy": bit_accuracy(ref_bits, ext_bits),
        "ber": ber(ref_bits, ext_bits),
        "nc": nc(ref_bits, ext_bits),
        "psnr": psnr(cover_rgb, stego_rgb),
    }


# -----------------------------
# Embedding / extraction
# -----------------------------

@dataclass
class ChaoticPack:
    materials: Dict[str, np.ndarray]
    joseph_perm: np.ndarray


@dataclass
class EmbedPassResult:
    stego_rgb_float: np.ndarray
    stego_rgb_u8: np.ndarray


@dataclass
class FullEmbedResult:
    stego_rgb_u8: np.ndarray
    stego_rgb_float: np.ndarray
    pass_logs: List[Dict[str, float]]
    extracted_internal_bits: np.ndarray
    extracted_u8_bits: np.ndarray
    chaotic_pack: ChaoticPack
    embedded_bits: np.ndarray


def prepare_chaos_pack(
    wm_shape: Tuple[int, int],
    num_blocks: int,
    key: ChaosKey,
    discard: int = 500,
) -> ChaoticPack:
    materials = prepare_chaotic_materials(
        key=key,
        watermark_shape=wm_shape,
        num_blocks=num_blocks,
        discard=discard,
    )
    joseph_perm = joseph_permutation_from_steps(materials["joseph_steps"])
    return ChaoticPack(materials=materials, joseph_perm=joseph_perm)


def encode_watermark_for_embedding(wm_bits: np.ndarray, chaos_pack: ChaoticPack) -> np.ndarray:
    scrambled, _ = scramble_bits_dynamic_joseph(wm_bits, chaos_pack.materials["joseph_steps"])
    encrypted = xor_bits(scrambled, chaos_pack.materials["xor_mask"])
    return encrypted.astype(np.uint8)


def decode_extracted_watermark(encoded_bits: np.ndarray, chaos_pack: ChaoticPack) -> np.ndarray:
    descrambled_xor = xor_bits(encoded_bits, chaos_pack.materials["xor_mask"])
    restored = inverse_scramble_bits_dynamic_joseph(descrambled_xor, chaos_pack.joseph_perm)
    return restored.astype(np.uint8)


def embed_watermark_single_pass(
    cover_rgb: np.ndarray,
    embedded_bits: np.ndarray,
    block_permutation: np.ndarray,
    delta: float = 80.0,
    roi_size: int = 256,
    block_size: int = 8,
    u_mode: str = "mean",
    sort_descending: bool = True,
    max_cell_jumps: int = 2,
) -> EmbedPassResult:
    if embedded_bits.shape != (32, 32):
        raise ValueError("This prototype expects a 32x32 binary watermark.")

    ycbcr = rgb_to_ycbcr(cover_rgb)
    y = ycbcr[..., 0]

    transform, pyr, lowpass = dtcwt_forward_lowpass(y)
    roi_rows, roi_cols = central_roi_slice(lowpass.shape, roi_size=roi_size)
    roi = lowpass[roi_rows, roi_cols].copy()

    num_blocks = (roi_size // block_size) * (roi_size // block_size)
    wm_flat = embedded_bits.ravel()
    if wm_flat.size != num_blocks:
        raise ValueError(f"Watermark bits ({wm_flat.size}) must equal number of blocks ({num_blocks}).")
    if block_permutation.size != num_blocks:
        raise ValueError("block_permutation has incompatible size.")

    u = projection_vector(dim=block_size, mode=u_mode)
    blocks = blocks_to_list(roi, block_size=block_size)

    for wm_idx, block_idx in enumerate(block_permutation.astype(np.int64)):
        bit = int(wm_flat[wm_idx])
        blocks[block_idx] = modify_block_with_bit(
            block=blocks[block_idx],
            bit=bit,
            delta=delta,
            u=u,
            sort_descending=sort_descending,
            max_cell_jumps=max_cell_jumps,
        )

    roi_mod = put_blocks_from_list(roi, blocks, block_size=block_size)
    lowpass_mod = lowpass.copy()
    lowpass_mod[roi_rows, roi_cols] = roi_mod
    y_mod = dtcwt_inverse_with_lowpass(transform, pyr, lowpass_mod)

    ycbcr_mod = ycbcr.copy()
    ycbcr_mod[..., 0] = y_mod
    rgb_mod_float = np.clip(ycbcr_to_rgb(ycbcr_mod), 0, 255)
    rgb_mod_u8 = np.clip(np.rint(rgb_mod_float), 0, 255).astype(np.uint8)
    return EmbedPassResult(stego_rgb_float=rgb_mod_float, stego_rgb_u8=rgb_mod_u8)


def extract_encoded_watermark(
    stego_rgb: np.ndarray,
    block_permutation: np.ndarray,
    delta: float = 80.0,
    roi_size: int = 256,
    block_size: int = 8,
    wm_shape: Tuple[int, int] = (32, 32),
    u_mode: str = "mean",
) -> np.ndarray:
    ycbcr = rgb_to_ycbcr(stego_rgb)
    y = ycbcr[..., 0]

    _, _, lowpass = dtcwt_forward_lowpass(y)
    roi_rows, roi_cols = central_roi_slice(lowpass.shape, roi_size=roi_size)
    roi = lowpass[roi_rows, roi_cols]

    u = projection_vector(dim=block_size, mode=u_mode)
    blocks = blocks_to_list(roi, block_size=block_size)

    num_bits = wm_shape[0] * wm_shape[1]
    bits = np.empty(num_bits, dtype=np.uint8)
    for wm_idx, block_idx in enumerate(block_permutation.astype(np.int64)):
        bits[wm_idx] = extract_bit_from_block(blocks[block_idx], delta, u)

    return bits.reshape(wm_shape)


def extract_watermark(
    stego_rgb: np.ndarray,
    chaos_pack: ChaoticPack,
    delta: float = 80.0,
    roi_size: int = 256,
    block_size: int = 8,
    wm_shape: Tuple[int, int] = (32, 32),
    u_mode: str = "mean",
) -> Tuple[np.ndarray, np.ndarray]:
    encoded_bits = extract_encoded_watermark(
        stego_rgb=stego_rgb,
        block_permutation=chaos_pack.materials["block_permutation"],
        delta=delta,
        roi_size=roi_size,
        block_size=block_size,
        wm_shape=wm_shape,
        u_mode=u_mode,
    )
    restored_bits = decode_extracted_watermark(encoded_bits, chaos_pack)
    return restored_bits, encoded_bits


def embed_watermark(
    cover_rgb: np.ndarray,
    wm_bits: np.ndarray,
    chaos_key: ChaosKey,
    chaos_discard: int = 500,
    delta: float = 80.0,
    roi_size: int = 256,
    block_size: int = 8,
    u_mode: str = "mean",
    sort_descending: bool = True,
    max_cell_jumps: int = 2,
    passes: int = 3,
) -> FullEmbedResult:
    current_cover = cover_rgb.astype(np.uint8)
    pass_logs: List[Dict[str, float]] = []
    last_float = current_cover.astype(np.float64)
    last_internal_bits = None
    last_u8_bits = None

    num_blocks = (roi_size // block_size) * (roi_size // block_size)
    chaos_pack = prepare_chaos_pack(
        wm_shape=wm_bits.shape,
        num_blocks=num_blocks,
        key=chaos_key,
        discard=chaos_discard,
    )
    embedded_bits = encode_watermark_for_embedding(wm_bits, chaos_pack)

    for pass_idx in range(1, max(1, passes) + 1):
        single = embed_watermark_single_pass(
            cover_rgb=current_cover,
            embedded_bits=embedded_bits,
            block_permutation=chaos_pack.materials["block_permutation"],
            delta=delta,
            roi_size=roi_size,
            block_size=block_size,
            u_mode=u_mode,
            sort_descending=sort_descending,
            max_cell_jumps=max_cell_jumps,
        )

        internal_bits, _ = extract_watermark(
            single.stego_rgb_float,
            chaos_pack=chaos_pack,
            delta=delta,
            roi_size=roi_size,
            block_size=block_size,
            wm_shape=wm_bits.shape,
            u_mode=u_mode,
        )
        u8_bits, _ = extract_watermark(
            single.stego_rgb_u8,
            chaos_pack=chaos_pack,
            delta=delta,
            roi_size=roi_size,
            block_size=block_size,
            wm_shape=wm_bits.shape,
            u_mode=u_mode,
        )

        internal_m = metrics_dict(wm_bits, internal_bits, cover_rgb, single.stego_rgb_u8)
        u8_m = metrics_dict(wm_bits, u8_bits, cover_rgb, single.stego_rgb_u8)
        pass_logs.append({
            "pass": float(pass_idx),
            "internal_accuracy": internal_m["accuracy"],
            "internal_ber": internal_m["ber"],
            "u8_accuracy": u8_m["accuracy"],
            "u8_ber": u8_m["ber"],
            "psnr": u8_m["psnr"],
        })

        current_cover = single.stego_rgb_u8
        last_float = single.stego_rgb_float
        last_internal_bits = internal_bits
        last_u8_bits = u8_bits

        if u8_m["accuracy"] >= 1.0:
            break

    return FullEmbedResult(
        stego_rgb_u8=current_cover,
        stego_rgb_float=last_float,
        pass_logs=pass_logs,
        extracted_internal_bits=last_internal_bits,
        extracted_u8_bits=last_u8_bits,
        chaotic_pack=chaos_pack,
        embedded_bits=embedded_bits,
    )


# -----------------------------
# CLI
# -----------------------------

def print_pass_logs(pass_logs: Sequence[Dict[str, float]]) -> None:
    if not pass_logs:
        return
    print("\nEmbedding passes:")
    print("pass | internal_acc | internal_BER | u8_acc     | u8_BER     | PSNR(dB)")
    print("-----+--------------+--------------+------------+------------+---------")
    for row in pass_logs:
        print(
            f"{int(row['pass']):4d} | "
            f"{row['internal_accuracy']:.6f} | "
            f"{row['internal_ber']:.6f} | "
            f"{row['u8_accuracy']:.6f} | "
            f"{row['u8_ber']:.6f} | "
            f"{row['psnr']:.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Watermark embed/extract demo with S1/S2/S3 integrated")
    parser.add_argument("--cover", type=str, default="data/lena.png", help="Path to cover image")
    parser.add_argument("--watermark", type=str, default="data/hse.png", help="Path to watermark image")
    parser.add_argument("--outdir", type=str, default="outputs", help="Output directory")
    parser.add_argument("--delta", type=float, default=80.0, help="Quantization step Delta")
    parser.add_argument("--threshold", type=int, default=128, help="Watermark binarization threshold")
    parser.add_argument("--passes", type=int, default=3, help="Number of repeated embedding passes")
    parser.add_argument("--chaos-discard", type=int, default=500, help="Number of discarded CICM iterations")
    parser.add_argument("--x0", type=float, default=1.0, help="Chaos key x0")
    parser.add_argument("--y0", type=float, default=1.0, help="Chaos key y0")
    parser.add_argument("--z0", type=float, default=1.0, help="Chaos key z0")
    parser.add_argument("--a", type=float, default=15.0, help="Chaos control parameter a")
    parser.add_argument("--b", type=float, default=15.0, help="Chaos control parameter b")
    parser.add_argument("--c", type=float, default=15.0, help="Chaos control parameter c")
    parser.add_argument(
        "--u-mode",
        type=str,
        default="mean",
        choices=["mean", "s1"],
        help="Projection vector mode: mean or s1",
    )
    parser.add_argument(
        "--max-cell-jumps",
        type=int,
        default=2,
        help="Search neighboring STDM cosets base ± k*Delta per block",
    )
    parser.add_argument(
        "--no-sort-singular-values",
        action="store_true",
        help="Disable descending sort of modified singular values before reconstruction",
    )
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    cover_rgb = load_rgb_image(args.cover)
    wm_bits = preprocess_watermark(args.watermark, size=(32, 32), threshold=args.threshold)
    chaos_key = ChaosKey(x0=args.x0, y0=args.y0, z0=args.z0, a=args.a, b=args.b, c=args.c)

    result = embed_watermark(
        cover_rgb=cover_rgb,
        wm_bits=wm_bits,
        chaos_key=chaos_key,
        chaos_discard=args.chaos_discard,
        delta=args.delta,
        u_mode=args.u_mode,
        sort_descending=not args.no_sort_singular_values,
        max_cell_jumps=max(0, args.max_cell_jumps),
        passes=max(1, args.passes),
    )

    stego_path = outdir / "stego.png"
    extracted_internal_path = outdir / "extracted_internal_watermark.png"
    extracted_u8_path = outdir / "extracted_watermark.png"
    extracted_reloaded_path = outdir / "extracted_reloaded_watermark.png"
    wm_preproc_path = outdir / "preprocessed_watermark.png"
    wm_embedded_path = outdir / "embedded_scrambled_xored_watermark.png"
    xor_mask_path = outdir / "xor_mask.png"

    save_rgb_image(stego_path, result.stego_rgb_u8)
    save_gray_image(extracted_internal_path, result.extracted_internal_bits * 255)
    save_gray_image(extracted_u8_path, result.extracted_u8_bits * 255)
    save_gray_image(wm_preproc_path, wm_bits * 255)
    save_gray_image(wm_embedded_path, result.embedded_bits * 255)
    save_gray_image(xor_mask_path, result.chaotic_pack.materials["xor_mask"] * 255)

    reloaded_stego = load_rgb_image(stego_path)
    extracted_reloaded_bits, extracted_reloaded_encoded = extract_watermark(
        reloaded_stego,
        chaos_pack=result.chaotic_pack,
        delta=args.delta,
        wm_shape=(32, 32),
        u_mode=args.u_mode,
    )
    save_gray_image(extracted_reloaded_path, extracted_reloaded_bits * 255)

    internal_metrics = metrics_dict(wm_bits, result.extracted_internal_bits, cover_rgb, result.stego_rgb_u8)
    u8_metrics = metrics_dict(wm_bits, result.extracted_u8_bits, cover_rgb, result.stego_rgb_u8)
    reloaded_metrics = metrics_dict(wm_bits, extracted_reloaded_bits, cover_rgb, reloaded_stego)

    print(f"Cover:               {args.cover}")
    print(f"Watermark:           {args.watermark}")
    print(f"Stego:               {stego_path}")
    print(f"Extracted internal:  {extracted_internal_path}")
    print(f"Extracted u8:        {extracted_u8_path}")
    print(f"Extracted reloaded:  {extracted_reloaded_path}")
    print(f"WM source:           {wm_preproc_path}")
    print(f"WM embedded(bits):   {wm_embedded_path}")
    print(f"XOR mask:            {xor_mask_path}")
    print(f"Delta:               {args.delta}")
    print(f"Passes:              {args.passes}")
    print(f"u-mode:              {args.u_mode}")
    print(f"Max cell jumps:      {args.max_cell_jumps}")
    print(f"Sort singular vals:  {not args.no_sort_singular_values}")
    print(f"Chaos discard:       {args.chaos_discard}")
    print(f"Chaos key:           x0={args.x0}, y0={args.y0}, z0={args.z0}, a={args.a}, b={args.b}, c={args.c}")

    print("\nFinal metrics:")
    print(
        f"Internal  -> Accuracy: {internal_metrics['accuracy']:.6f}, "
        f"BER: {internal_metrics['ber']:.6f}, "
        f"NC: {internal_metrics['nc']:.6f}, "
        f"PSNR: {internal_metrics['psnr']:.4f} dB"
    )
    print(
        f"u8        -> Accuracy: {u8_metrics['accuracy']:.6f}, "
        f"BER: {u8_metrics['ber']:.6f}, "
        f"NC: {u8_metrics['nc']:.6f}, "
        f"PSNR: {u8_metrics['psnr']:.4f} dB"
    )
    print(
        f"Reloaded  -> Accuracy: {reloaded_metrics['accuracy']:.6f}, "
        f"BER: {reloaded_metrics['ber']:.6f}, "
        f"NC: {reloaded_metrics['nc']:.6f}, "
        f"PSNR: {reloaded_metrics['psnr']:.4f} dB"
    )

    print_pass_logs(result.pass_logs)


if __name__ == "__main__":
    main()
