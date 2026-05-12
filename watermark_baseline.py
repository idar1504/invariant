from __future__ import annotations

import math

import cv2  # type: ignore
import dtcwt  # type: ignore
import numpy as np
from skimage.metrics import structural_similarity as ssim  # type: ignore


SVD_K = 3


def rgb_to_ycbcr(img_rgb_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    img = img_rgb_u8.astype(np.float64)
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    return y, cb, cr


def ycbcr_to_rgb(y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    y = y.astype(np.float64)
    cb = cb.astype(np.float64)
    cr = cr.astype(np.float64)
    r = y + 1.402 * (cr - 128.0)
    g = y - 0.344136 * (cb - 128.0) - 0.714136 * (cr - 128.0)
    b = y + 1.772 * (cb - 128.0)
    out = np.stack([r, g, b], axis=-1)
    return np.clip(out, 0, 255).astype(np.uint8)


def _sec(x: float, eps: float = 1e-12) -> float:
    c = math.cos(x)
    if abs(c) < eps:
        c = eps if c >= 0 else -eps
    return 1.0 / c


def cicm_sequences(
    x0: float,
    y0: float,
    z0: float,
    a: float = 15.0,
    b: float = 15.0,
    c: float = 15.0,
    n: int = 5000,
    discard: int = 500,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x, y, z = float(x0), float(y0), float(z0)
    total = discard + n
    s1 = np.empty(n, dtype=np.float64)
    s2 = np.empty(n, dtype=np.float64)
    s3 = np.empty(n, dtype=np.float64)
    kept = 0

    for t in range(total):
        sy = math.sin(a * y)
        sz = math.sin(a * z)
        x_next = math.sin(21.0 / (sy if abs(sy) > 1e-12 else 1e-12)) * math.cos(b * _sec(c * z))
        y_next = math.sin(21.0 / (sz if abs(sz) > 1e-12 else 1e-12)) * math.cos(b * _sec(c * x_next))
        sx = math.sin(a * x_next)
        z_next = math.sin(21.0 / (sx if abs(sx) > 1e-12 else 1e-12)) * math.cos(b * _sec(c * y_next))
        x, y, z = x_next, y_next, z_next
        if t >= discard:
            s1[kept], s2[kept], s3[kept] = x, y, z
            kept += 1
    return s1, s2, s3


def frac01(arr: np.ndarray) -> np.ndarray:
    a = np.abs(arr)
    return a - np.floor(a)


def josephus_perm(n: int, steps01: np.ndarray) -> np.ndarray:
    remaining = list(range(n))
    out = np.empty(n, dtype=np.int64)
    idx = 0
    for t in range(n):
        length = len(remaining)
        k = 1 + int(math.floor(float(steps01[t]) * length))
        idx = (idx + k - 1) % length
        out[t] = remaining.pop(idx)
    return out


def scramble_bits(bits01_flat: np.ndarray, s1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = bits01_flat.size
    perm = josephus_perm(n, frac01(s1[:n]))
    scrambled = bits01_flat[perm]
    inv_perm = np.argsort(perm)
    return scrambled, inv_perm


def xor_encrypt(bits2d: np.ndarray, s2: np.ndarray) -> np.ndarray:
    h, w = bits2d.shape
    key = (frac01(s2[: h * w]).reshape(h, w) > 0.5).astype(np.uint8)
    return bits2d.astype(np.uint8) ^ key


def center_crop(arr: np.ndarray, size: int) -> tuple[np.ndarray, tuple[int, int]]:
    h, w = arr.shape
    if size > h or size > w:
        raise ValueError(f"center_crop size={size} exceeds array size {(h, w)}")
    top = (h - size) // 2
    left = (w - size) // 2
    return arr[top : top + size, left : left + size].copy(), (top, left)


def paste_crop(dst: np.ndarray, crop: np.ndarray, top_left: tuple[int, int]) -> np.ndarray:
    top, left = top_left
    h, w = crop.shape
    out = dst.copy()
    out[top : top + h, left : left + w] = crop
    return out


def blocks8x8_view(region: np.ndarray) -> np.ndarray:
    if region.shape != (256, 256):
        raise ValueError(f"Expected region 256x256, got {region.shape}")
    return region.reshape(32, 8, 32, 8).swapaxes(1, 2).reshape(1024, 8, 8)


def blocks8x8_unview(blocks: np.ndarray) -> np.ndarray:
    if blocks.shape != (1024, 8, 8):
        raise ValueError(f"Expected blocks 1024x8x8, got {blocks.shape}")
    return blocks.reshape(32, 32, 8, 8).swapaxes(1, 2).reshape(256, 256)


class LowpassTransform:
    def __init__(self, prefer_dtcwt: bool = True):
        self.prefer_dtcwt = True
        self._t = dtcwt.Transform2d()

    def forward(self, img2d: np.ndarray) -> tuple[np.ndarray, object]:
        pyr = self._t.forward(img2d, nlevels=1)
        return pyr.lowpass, pyr

    def inverse(self, lowpass: np.ndarray, state: object) -> np.ndarray:
        pyr = state
        pyr2 = dtcwt.Pyramid(lowpass=lowpass, highpasses=pyr.highpasses, scales=getattr(pyr, "scales", None))
        return self._t.inverse(pyr2)


def unit_projection_vector(seed01: np.ndarray, k: int = SVD_K) -> np.ndarray:
    v = frac01(seed01[:k]).astype(np.float64) + 1e-8
    n = np.linalg.norm(v)
    if n < 1e-12:
        v = np.ones(k, dtype=np.float64)
        n = np.linalg.norm(v)
    return v / n


def project_descending_nonnegative(v: np.ndarray) -> np.ndarray:
    a = np.asarray(v, dtype=np.float64)
    z = -a
    blocks: list[tuple[float, int]] = [(float(z[0]), 1)]
    for val in z[1:]:
        blocks.append((float(val), 1))
        while len(blocks) >= 2 and blocks[-2][0] > blocks[-1][0]:
            s1, n1 = blocks[-2]
            s2, n2 = blocks[-1]
            avg = (s1 * n1 + s2 * n2) / (n1 + n2)
            blocks[-2:] = [(avg, n1 + n2)]
    out = []
    for avg, n in blocks:
        out.extend([avg] * n)
    out = -np.array(out, dtype=np.float64)
    out = np.maximum(out, 0.0)
    return out


def _stdm_dither(bit: int, delta: float) -> float:
    d = delta / 4.0
    return d if int(bit) == 0 else -d


def _stdm_quantize_scalar(x_tilde: float, bit: int, delta: float) -> float:
    d_m = _stdm_dither(bit, delta)
    w = x_tilde + d_m
    return delta * round(w / delta) - d_m


def embed_bit_in_block(block: np.ndarray, bit: int, u: np.ndarray, delta: float) -> np.ndarray:
    u_mat, s, vt = np.linalg.svd(block, full_matrices=True)
    k = len(u)
    x = s[:k].copy()
    x_tilde = float(np.dot(x, u))

    y_tilde = _stdm_quantize_scalar(x_tilde, int(bit), delta)
    y = x + (y_tilde - x_tilde) * u
    y_proj = project_descending_nonnegative(y)

    s_new = s.copy()
    s_new[:k] = y_proj

    s_matrix = np.zeros_like(block, dtype=np.float64)
    np.fill_diagonal(s_matrix, s_new)
    return u_mat @ s_matrix @ vt


def extract_bit_from_block(block: np.ndarray, u: np.ndarray, delta: float) -> int:
    _, s, _ = np.linalg.svd(block, full_matrices=True)
    k = len(u)
    e = float(np.dot(s[:k], u))

    d = delta / 4.0
    w0 = delta * round((e + d) / delta) - d
    w1 = delta * round((e - d) / delta) + d
    return 0 if abs(w0 - e) < abs(w1 - e) else 1


def embed_watermark(
    host_rgb_u8: np.ndarray,
    watermark_bits_2d: np.ndarray,
    key: dict,
    Delta: float = 80.0,
    prefer_dtcwt: bool = True,
) -> tuple[np.ndarray, dict]:
    if watermark_bits_2d.shape != (32, 32):
        raise ValueError("Watermark must be 32x32 bits.")
    wm = watermark_bits_2d.astype(np.uint8)

    n_bits = 32 * 32
    need = n_bits + 64
    s1, s2, s3 = cicm_sequences(
        key["x0"], key["y0"], key["z0"], key.get("a", 15.0), key.get("b", 15.0), key.get("c", 15.0), n=need
    )

    flat = wm.flatten()
    scrambled, inv_perm = scramble_bits(flat, s1)
    enc2d = xor_encrypt(scrambled.reshape(32, 32), s2)
    enc_flat = enc2d.flatten()

    y, cb, cr = rgb_to_ycbcr(host_rgb_u8)
    tr = LowpassTransform(prefer_dtcwt=prefer_dtcwt)
    low, state = tr.forward(y)

    if low.shape[0] < 256 or low.shape[1] < 256:
        raise ValueError(f"Lowpass too small {low.shape}, need at least 256x256.")

    region, top_left = center_crop(low, 256)
    blocks = blocks8x8_view(region)
    block_perm = np.argsort(frac01(s3[:n_bits]))
    u = unit_projection_vector(frac01(s3[n_bits : n_bits + 16]), k=SVD_K)

    blocks_mod = blocks.copy()
    for idx, blk_idx in enumerate(block_perm):
        blocks_mod[blk_idx] = embed_bit_in_block(blocks_mod[blk_idx], int(enc_flat[idx]), u, Delta)

    region_mod = blocks8x8_unview(blocks_mod)
    low_mod = paste_crop(low, region_mod, top_left)
    y_w = tr.inverse(low_mod, state)
    watermarked = ycbcr_to_rgb(y_w, cb, cr)

    debug_enc = np.empty(n_bits, dtype=np.uint8)
    for idx, blk_idx in enumerate(block_perm):
        debug_enc[idx] = extract_bit_from_block(blocks_mod[blk_idx], u, Delta)

    # print("BER direct from blocks_mod:", np.mean(debug_enc != enc_flat))

    return watermarked, {
        "inv_perm": inv_perm,
        "block_perm": block_perm,
        "u": u,
        "Delta": float(Delta),
        "key": dict(key),
        "prefer_dtcwt_used": True,
    }


def extract_watermark(watermarked_rgb_u8: np.ndarray, embed_state: dict, prefer_dtcwt: bool = True) -> np.ndarray:
    key = embed_state["key"]
    delta = float(embed_state["Delta"])
    block_perm = np.array(embed_state["block_perm"], dtype=np.int64)
    inv_perm = np.array(embed_state["inv_perm"], dtype=np.int64)
    u = np.array(embed_state["u"], dtype=np.float64)

    n_bits = 32 * 32
    need = n_bits + 64
    _, s2, _ = cicm_sequences(
        key["x0"], key["y0"], key["z0"], key.get("a", 15.0), key.get("b", 15.0), key.get("c", 15.0), n=need
    )

    y, _, _ = rgb_to_ycbcr(watermarked_rgb_u8)
    tr = LowpassTransform(prefer_dtcwt=prefer_dtcwt)
    low, _ = tr.forward(y)
    region, _ = center_crop(low, 256)
    blocks = blocks8x8_view(region)

    enc_flat = np.empty(n_bits, dtype=np.uint8)
    for idx, blk_idx in enumerate(block_perm):
        enc_flat[idx] = extract_bit_from_block(blocks[blk_idx], u, delta)

    dec2d = xor_encrypt(enc_flat.reshape(32, 32), s2)
    dec_flat = dec2d.flatten()
    descrambled = dec_flat[inv_perm]
    return descrambled.reshape(32, 32).astype(np.uint8)


def psnr(img_a_u8: np.ndarray, img_b_u8: np.ndarray) -> float:
    a = img_a_u8.astype(np.float64)
    b = img_b_u8.astype(np.float64)
    mse = np.mean((a - b) ** 2)
    if mse <= 1e-12:
        return float("inf")
    return 10.0 * math.log10((255.0**2) / mse)


def ssim_rgb(img_a_u8: np.ndarray, img_b_u8: np.ndarray) -> float:
    vals = [ssim(img_a_u8[..., ch], img_b_u8[..., ch], data_range=255.0) for ch in range(3)]
    return float(np.mean(vals))


def nc(w1: np.ndarray, w2: np.ndarray) -> float:
    a = w1.astype(np.float64).flatten()
    b = w2.astype(np.float64).flatten()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)


def ber(w1: np.ndarray, w2: np.ndarray) -> float:
    a = w1.astype(np.uint8).flatten()
    b = w2.astype(np.uint8).flatten()
    return float(np.mean(a != b))


def _read_image_rgb(path: str) -> np.ndarray:
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _write_image_rgb(path: str, rgb_u8: np.ndarray) -> None:
    cv2.imwrite(path, cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR))


def _read_watermark_bits_32(path: str, thresh: int = 128) -> np.ndarray:
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise FileNotFoundError(path)
    g = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA)
    return (g >= thresh).astype(np.uint8)


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 5:
        print("Usage: python watermark_baseline.py host_rgb.png watermark.png out_wm.png out_extracted.png")
        sys.exit(1)

    host_path, wm_path, out_wm_path, out_ext_path = sys.argv[1:5]
    host = _read_image_rgb(host_path)
    wm_bits = _read_watermark_bits_32(wm_path)
    key = {"x0": 1.0, "y0": 1.0, "z0": 1.0, "a": 15.0, "b": 15.0, "c": 15.0}

    watermarked, state = embed_watermark(host, wm_bits, key, Delta=80.0, prefer_dtcwt=True)
    extracted = extract_watermark(watermarked, state, prefer_dtcwt=True)

    _write_image_rgb(out_wm_path, watermarked)
    cv2.imwrite(out_ext_path, (extracted * 255).astype(np.uint8))

    print("PSNR:", psnr(host, watermarked))
    print("SSIM:", ssim_rgb(host, watermarked))
    print("NC  :", nc(wm_bits, extracted))
    print("BER :", ber(wm_bits, extracted))
    print("Transform used: DTCWT")
