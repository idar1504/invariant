# -*- coding: utf-8 -*-
"""
Full ORB synchronization pipeline for watermark_baseline.py:

1) embed watermark into cover image using watermark_baseline.py;
2) save stego image and extraction state/key;
3) call the RST attack script;
4) align the attacked image to the reference image using ORB + homography;
5) load the saved state/key;
6) extract watermark from the ORB-aligned image;
7) compute BER/NC and save all outputs into a separate run folder.

Expected layout:
    D:/projects/invariantBKF/
        watermark_baseline.py
        orb_watermark_full_pipeline.py
        generate_single_rst_attack_optional_shift.py

Example:
    python orb_watermark_full_pipeline.py --cover ./data/cover/C0001.bmp --watermark ./data/hse.png

By default this pipeline calls the attack with tx/ty shift enabled because ORB is the
synchronization method. Use --no-attack-shift to disable tx/ty in this pipeline.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2  # type: ignore
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

try:
    import watermark_baseline as wb  # type: ignore
except Exception as exc:
    raise SystemExit(
        "Не удалось импортировать watermark_baseline.py. "
        "Положи этот файл рядом с orb_watermark_full_pipeline.py. "
        "Исходная ошибка: %r" % exc
    )

IMAGE_EXTS = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}


def now_stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def ensure_image_path(path: str | Path, name: str) -> Path:
    p = Path(path).resolve()
    if not p.exists():
        raise FileNotFoundError("%s not found: %s" % (name, p))
    if p.suffix.lower() not in IMAGE_EXTS:
        raise ValueError("%s must be an image file, got: %s" % (name, p))
    return p


def to_jsonable(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    return obj


def write_json(path: str | Path, data: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(str(path), "w", encoding="utf-8") as f:
        json.dump(to_jsonable(data), f, ensure_ascii=False, indent=2)


def read_json(path: str | Path) -> Dict[str, Any]:
    with open(str(path), "r", encoding="utf-8") as f:
        return json.load(f)


def save_pickle(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(str(path), "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_pickle(path: str | Path) -> Any:
    with open(str(path), "rb") as f:
        return pickle.load(f)


def read_bgr(path: str | Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(str(path))
    return img


def write_bgr(path: str | Path, img_bgr: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() not in IMAGE_EXTS:
        raise ValueError("Invalid output image extension: %s" % path)
    ok = cv2.imwrite(str(path), img_bgr)
    if not ok:
        raise IOError("cv2.imwrite failed: %s" % path)


def bgr_to_rgb(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def rgb_to_bgr(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def save_watermark_bits(path: str | Path, bits: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), (bits.astype(np.uint8) * 255))


def build_run_dirs(out_dir: Optional[str], cover_path: Path) -> Dict[str, Path]:
    if out_dir:
        root = Path(out_dir).resolve()
    else:
        root = (Path("outputs") / ("orb_pipeline_" + cover_path.stem + "_" + now_stamp())).resolve()

    dirs = {
        "root": root,
        "images": root / "images",
        "debug": root / "debug",
        "state": root / "state",
        "reports": root / "reports",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def create_default_key(args: argparse.Namespace) -> Dict[str, float]:
    return {
        "x0": float(args.key_x0),
        "y0": float(args.key_y0),
        "z0": float(args.key_z0),
        "a": float(args.key_a),
        "b": float(args.key_b),
        "c": float(args.key_c),
    }


def embed_and_save(
    cover_path: Path,
    watermark_path: Path,
    dirs: Dict[str, Path],
    args: argparse.Namespace,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any], Dict[str, Path]]:
    cover_rgb = wb._read_image_rgb(str(cover_path))
    wm_bits = wb._read_watermark_bits_32(str(watermark_path), thresh=args.watermark_threshold)
    key = create_default_key(args)

    stego_rgb, embed_state = wb.embed_watermark(
        cover_rgb,
        wm_bits,
        key,
        Delta=float(args.delta),
        prefer_dtcwt=not args.no_dtcwt,
    )

    stego_path = dirs["images"] / (cover_path.stem + "_stego.bmp")
    wm_original_path = dirs["images"] / "watermark_original_32.png"
    state_path = dirs["state"] / "embed_state.pkl"
    state_json_path = dirs["state"] / "embed_state_readable.json"
    key_json_path = dirs["state"] / "key.json"

    wb._write_image_rgb(str(stego_path), stego_rgb)
    save_watermark_bits(wm_original_path, wm_bits)
    save_pickle(state_path, embed_state)
    write_json(state_json_path, embed_state)
    write_json(key_json_path, key)

    embed_report = {
        "cover_image": str(cover_path),
        "watermark_image": str(watermark_path),
        "stego_image": str(stego_path),
        "state_pickle": str(state_path),
        "delta": float(args.delta),
        "psnr_cover_stego": wb.psnr(cover_rgb, stego_rgb),
        "ssim_cover_stego": wb.ssim_rgb(cover_rgb, stego_rgb),
        "transform_used": "DTCWT" if embed_state.get("prefer_dtcwt_used") else "PyWavelets(DWT fallback)",
    }
    write_json(dirs["reports"] / "01_embedding_report.json", embed_report)

    paths = {
        "stego": stego_path,
        "wm_original": wm_original_path,
        "state_pickle": state_path,
        "state_json": state_json_path,
        "key_json": key_json_path,
    }
    return cover_rgb, wm_bits, stego_rgb, embed_state, paths


def resolve_attack_script(args: argparse.Namespace) -> Path:
    if args.attack_script:
        p = Path(args.attack_script)
        if not p.is_absolute():
            p = (SCRIPT_DIR / p).resolve()
    else:
        # New preferred name.
        p = (SCRIPT_DIR / "generate_single_rst_attack_optional_shift.py").resolve()
        # Backward-compatible fallback if user renames the file to the old name.
        if not p.exists():
            old = (SCRIPT_DIR / "generate_single_rst_attack_no_shift.py").resolve()
            if old.exists():
                p = old
    if not p.exists():
        raise FileNotFoundError("Attack script not found: %s" % p)
    return p


def add_optional_float(cmd: List[str], name: str, value: Optional[float]) -> None:
    if value is not None:
        cmd.extend([name, str(float(value))])


def call_attack_script(
    stego_path: Path,
    dirs: Dict[str, Path],
    args: argparse.Namespace,
) -> Tuple[Path, Path, Dict[str, Any], List[str]]:
    attack_script = resolve_attack_script(args)
    attacked_path = dirs["images"] / (stego_path.stem + "_attacked.bmp")
    attack_json_path = dirs["reports"] / "02_attack_report.json"

    cmd: List[str] = [
        sys.executable,
        str(attack_script),
        "--image",
        str(stego_path),
        "--out",
        str(attacked_path),
        "--out-json",
        str(attack_json_path),
        "--theta-min",
        str(args.theta_min),
        "--theta-max",
        str(args.theta_max),
        "--sx-min",
        str(args.sx_min),
        "--sx-max",
        str(args.sx_max),
        "--sy-min",
        str(args.sy_min),
        "--sy-max",
        str(args.sy_max),
    ]

    add_optional_float(cmd, "--theta", args.theta)
    add_optional_float(cmd, "--sx", args.sx)
    add_optional_float(cmd, "--sy", args.sy)

    if args.attack_with_shift:
        cmd.append("--with-shift")
        cmd.extend([
            "--tx-min",
            str(args.tx_min),
            "--tx-max",
            str(args.tx_max),
            "--ty-min",
            str(args.ty_min),
            "--ty-max",
            str(args.ty_max),
        ])
        add_optional_float(cmd, "--tx", args.tx)
        add_optional_float(cmd, "--ty", args.ty)

    if args.seed is not None:
        cmd.extend(["--seed", str(int(args.seed))])

    completed = subprocess.run(cmd, cwd=str(SCRIPT_DIR), text=True, capture_output=True)
    attack_subprocess_report = {
        "cmd": cmd,
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
    }
    write_json(dirs["reports"] / "02_attack_subprocess_report.json", attack_subprocess_report)

    if completed.returncode != 0:
        raise RuntimeError(
            "Attack script failed with code %s. See: %s\nSTDERR:\n%s"
            % (completed.returncode, dirs["reports"] / "02_attack_subprocess_report.json", completed.stderr)
        )

    attack_report = read_json(attack_json_path)
    return attacked_path, attack_json_path, attack_report, cmd


def create_orb(args: argparse.Namespace):
    """Create ORB detector/descriptor."""
    try:
        score_type = cv2.ORB_HARRIS_SCORE if args.orb_score_type == "harris" else cv2.ORB_FAST_SCORE
        return cv2.ORB_create(
            nfeatures=int(args.orb_nfeatures),
            scaleFactor=float(args.orb_scale_factor),
            nlevels=int(args.orb_nlevels),
            edgeThreshold=int(args.orb_edge_threshold),
            firstLevel=int(args.orb_first_level),
            WTA_K=int(args.orb_wta_k),
            scoreType=score_type,
            patchSize=int(args.orb_patch_size),
            fastThreshold=int(args.orb_fast_threshold),
        )
    except AttributeError as exc:
        raise RuntimeError(
            "В установленном OpenCV нет ORB_create. Проверь установку opencv-python/opencv-contrib-python."
        ) from exc


def filter_keypoints_by_size(kp, des, min_size: float):
    if kp is None or len(kp) == 0 or des is None:
        return [], None
    keep_indices = [i for i, k in enumerate(kp) if k.size >= min_size]
    kp_f = [kp[i] for i in keep_indices]
    if len(kp_f) == 0:
        return [], None
    des_f = des[np.asarray(keep_indices, dtype=np.int64)]
    return kp_f, des_f


def match_orb_descriptors(
    des_att: np.ndarray,
    des_ref: np.ndarray,
    ratio: float,
    max_good: int,
    wta_k: int,
    fallback_crosscheck: bool = True,
) -> Tuple[List[Any], str]:
    """
    Match ORB binary descriptors.

    ORB descriptors are binary, so Hamming distance is used instead of L2.
    For WTA_K = 3 or 4 OpenCV recommends NORM_HAMMING2; otherwise NORM_HAMMING.
    """
    if des_att is None or des_ref is None:
        return [], "none"

    norm_type = cv2.NORM_HAMMING2 if int(wta_k) in (3, 4) else cv2.NORM_HAMMING
    bf = cv2.BFMatcher(norm_type, crossCheck=False)
    knn = bf.knnMatch(des_att, des_ref, k=2)

    good = []
    for pair in knn:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < float(ratio) * n.distance:
            good.append(m)
    good = sorted(good, key=lambda x: x.distance)

    if len(good) < 8 and fallback_crosscheck:
        bf2 = cv2.BFMatcher(norm_type, crossCheck=True)
        cc = bf2.match(des_att, des_ref)
        cc = sorted(cc, key=lambda x: x.distance)
        take = max(8, int(len(cc) * 0.20))
        good = cc[:take]
        method = "BF_Hamming_crossCheck_top20_fallback"
    else:
        method = "BF_Hamming_knn_Lowe_ratio"

    if max_good > 0 and len(good) > max_good:
        good = good[:max_good]
    return good, method


def _match_point_pair_for_report(kp_ref, kp_att, match):
    """
    Возвращает пару точек для отчётной визуализации.

    Важно: в текущем коде сопоставление выполняется как des_att -> des_ref,
    поэтому:
        match.queryIdx -> точка атакованного изображения;
        match.trainIdx -> точка эталонного/оригинального изображения.
    """
    x_ref, y_ref = kp_ref[match.trainIdx].pt
    x_att, y_att = kp_att[match.queryIdx].pt
    return (float(x_ref), float(y_ref)), (float(x_att), float(y_att))


def draw_orb_report_image(
    reference_bgr: np.ndarray,
    attacked_bgr: np.ndarray,
    kp_ref,
    kp_att,
    matches: List[Any],
    out_path: str | Path,
    max_matches: int = 80,
) -> None:
    """
    Сохраняет изображение для отчёта без текстовых подписей:
    слева — исходное/эталонное изображение, справа — атакованное,
    соответствующие ORB-точки соединены линиями.
    """
    if not matches:
        return

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    matches_to_draw = list(matches)
    if max_matches > 0 and len(matches_to_draw) > max_matches:
        matches_to_draw = matches_to_draw[:max_matches]

    h_ref, w_ref = reference_bgr.shape[:2]
    h_att, w_att = attacked_bgr.shape[:2]
    gap = 25

    canvas_h = max(h_ref, h_att)
    canvas_w = w_ref + gap + w_att
    canvas = np.full((canvas_h, canvas_w, 3), 255, dtype=np.uint8)

    x_ref0 = 0
    x_att0 = w_ref + gap

    canvas[0:h_ref, x_ref0:x_ref0 + w_ref] = reference_bgr
    canvas[0:h_att, x_att0:x_att0 + w_att] = attacked_bgr

    # Детерминированная палитра: линии различаются, но результат повторяемый.
    rng = np.random.default_rng(12345)
    colors = rng.integers(40, 230, size=(len(matches_to_draw), 3), dtype=np.uint8)

    for idx, match in enumerate(matches_to_draw):
        (x_ref, y_ref), (x_att, y_att) = _match_point_pair_for_report(kp_ref, kp_att, match)

        p_ref = (int(round(x_ref + x_ref0)), int(round(y_ref)))
        p_att = (int(round(x_att + x_att0)), int(round(y_att)))
        color = tuple(int(v) for v in colors[idx].tolist())

        cv2.line(canvas, p_ref, p_att, color, 1, cv2.LINE_AA)
        cv2.circle(canvas, p_ref, 4, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, p_att, 4, color, -1, cv2.LINE_AA)

    write_bgr(out_path, canvas)


def align_with_orb(
    attacked_path: Path,
    reference_path: Path,
    aligned_path: Path,
    matches_path: Path,
    report_matches_path: Path,
    report_inliers_path: Path,
    homography_json_path: Path,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    attacked_bgr = read_bgr(attacked_path)
    reference_bgr = read_bgr(reference_path)

    gray_att = cv2.cvtColor(attacked_bgr, cv2.COLOR_BGR2GRAY)
    gray_ref = cv2.cvtColor(reference_bgr, cv2.COLOR_BGR2GRAY)

    orb = create_orb(args)
    kp_att, des_att = orb.detectAndCompute(gray_att, None)
    kp_ref, des_ref = orb.detectAndCompute(gray_ref, None)

    n_kp_att_raw = 0 if kp_att is None else len(kp_att)
    n_kp_ref_raw = 0 if kp_ref is None else len(kp_ref)

    kp_att, des_att = filter_keypoints_by_size(kp_att, des_att, float(args.min_keypoint_size))
    kp_ref, des_ref = filter_keypoints_by_size(kp_ref, des_ref, float(args.min_keypoint_size))

    n_kp_att = len(kp_att)
    n_kp_ref = len(kp_ref)

    if des_att is None or des_ref is None or n_kp_att < 4 or n_kp_ref < 4:
        raise RuntimeError(
            "Недостаточно ORB-точек: attacked=%s, reference=%s" % (n_kp_att, n_kp_ref)
        )

    good, match_method = match_orb_descriptors(
        des_att,
        des_ref,
        ratio=float(args.lowe_ratio),
        max_good=int(args.max_good_matches),
        wta_k=int(args.orb_wta_k),
        fallback_crosscheck=True,
    )

    if len(good) < int(args.min_good_matches):
        raise RuntimeError(
            "Недостаточно совпадений ORB: %s < %s" % (len(good), args.min_good_matches)
        )

    matches_img = cv2.drawMatches(
        attacked_bgr,
        kp_att,
        reference_bgr,
        kp_ref,
        good,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    write_bgr(matches_path, matches_img)

    src_pts = np.float32([kp_att[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp_ref[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(
        src_pts,
        dst_pts,
        cv2.RANSAC,
        ransacReprojThreshold=float(args.ransac_reproj_threshold),
        maxIters=int(args.ransac_max_iters),
        confidence=float(args.ransac_confidence),
    )

    if H is None or np.isnan(H).any() or np.isinf(H).any():
        raise RuntimeError("Homography was not estimated correctly.")

    h_ref, w_ref = reference_bgr.shape[:2]
    aligned_bgr = cv2.warpPerspective(
        attacked_bgr,
        H,
        (w_ref, h_ref),
        flags=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    write_bgr(aligned_path, aligned_bgr)

    inlier_count = int(mask.ravel().sum()) if mask is not None else 0
    inlier_ratio = float(inlier_count / max(len(good), 1))

    if mask is not None:
        inlier_matches = [m for m, ok in zip(good, mask.ravel().astype(bool)) if ok]
    else:
        inlier_matches = []

    draw_orb_report_image(
        reference_bgr=reference_bgr,
        attacked_bgr=attacked_bgr,
        kp_ref=kp_ref,
        kp_att=kp_att,
        matches=good,
        out_path=report_matches_path,
        max_matches=int(args.report_max_matches),
    )

    draw_orb_report_image(
        reference_bgr=reference_bgr,
        attacked_bgr=attacked_bgr,
        kp_ref=kp_ref,
        kp_att=kp_att,
        matches=inlier_matches,
        out_path=report_inliers_path,
        max_matches=int(args.report_max_matches),
    )

    report = {
        "attacked_image": str(attacked_path),
        "reference_image": str(reference_path),
        "aligned_image": str(aligned_path),
        "matches_debug_image": str(matches_path),
        "report_matches_image": str(report_matches_path),
        "report_inliers_image": str(report_inliers_path),
        "reference_hw": list(reference_bgr.shape[:2]),
        "aligned_hw": list(aligned_bgr.shape[:2]),
        "orb": {
            "raw_keypoints_attacked": n_kp_att_raw,
            "raw_keypoints_reference": n_kp_ref_raw,
            "filtered_keypoints_attacked": n_kp_att,
            "filtered_keypoints_reference": n_kp_ref,
            "min_keypoint_size": float(args.min_keypoint_size),
            "match_method": match_method,
            "good_matches": int(len(good)),
            "inliers": inlier_count,
            "inlier_ratio": inlier_ratio,
        },
        "homography_attacked_to_reference": H.tolist(),
        "ransac": {
            "reproj_threshold": float(args.ransac_reproj_threshold),
            "max_iters": int(args.ransac_max_iters),
            "confidence": float(args.ransac_confidence),
        },
    }
    write_json(homography_json_path, report)
    return report


def extract_and_evaluate(
    aligned_path: Path,
    state_pickle_path: Path,
    wm_bits: np.ndarray,
    dirs: Dict[str, Path],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    aligned_rgb = wb._read_image_rgb(str(aligned_path))
    saved_state = load_pickle(state_pickle_path)
    extracted = wb.extract_watermark(aligned_rgb, saved_state, prefer_dtcwt=not args.no_dtcwt)

    extracted_path = dirs["images"] / "watermark_extracted_after_orb.png"
    save_watermark_bits(extracted_path, extracted)

    report = {
        "aligned_image": str(aligned_path),
        "state_pickle_used": str(state_pickle_path),
        "extracted_watermark": str(extracted_path),
        "BER": wb.ber(wm_bits, extracted),
        "NC": wb.nc(wm_bits, extracted),
        "bit_accuracy": 1.0 - wb.ber(wm_bits, extracted),
    }
    write_json(dirs["reports"] / "04_extraction_report.json", report)
    return report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Embed watermark -> attack -> ORB align -> extract watermark -> evaluate BER."
    )
    p.add_argument("--cover", required=True, help="Original cover image path.")
    p.add_argument("--watermark", required=True, help="Watermark image path. It will be resized/binarized to 32x32.")
    p.add_argument("--out-dir", default="", help="Output run folder. Default: outputs/orb_pipeline_<cover>_<timestamp>.")

    p.add_argument("--attack-script", default="", help="Path to attack script. Default: file next to this script.")
    p.add_argument("--delta", type=float, default=80.0, help="STDM quantization step for watermark_baseline.")
    p.add_argument("--watermark-threshold", type=int, default=128)
    p.add_argument("--no-dtcwt", action="store_true", help="Use PyWavelets fallback instead of DTCWT if watermark_baseline supports it.")

    # Attack parameters. If theta/sx/sy are omitted, the attack script samples them randomly.
    p.add_argument("--theta", type=float, default=None)
    p.add_argument("--sx", type=float, default=None)
    p.add_argument("--sy", type=float, default=None)
    p.add_argument("--tx", type=float, default=None)
    p.add_argument("--ty", type=float, default=None)
    p.add_argument("--theta-min", type=float, default=-20.0)
    p.add_argument("--theta-max", type=float, default=20.0)
    p.add_argument("--sx-min", type=float, default=0.85)
    p.add_argument("--sx-max", type=float, default=1.15)
    p.add_argument("--sy-min", type=float, default=0.85)
    p.add_argument("--sy-max", type=float, default=1.15)
    p.add_argument("--tx-min", type=float, default=-30.0)
    p.add_argument("--tx-max", type=float, default=30.0)
    p.add_argument("--ty-min", type=float, default=-30.0)
    p.add_argument("--ty-max", type=float, default=30.0)
    p.add_argument("--seed", type=int, default=None)

    shift_group = p.add_mutually_exclusive_group()
    shift_group.add_argument(
        "--attack-with-shift",
        dest="attack_with_shift",
        action="store_true",
        default=True,
        help="Call attack with tx/ty. Default for this ORB pipeline: enabled.",
    )
    shift_group.add_argument(
        "--no-attack-shift",
        dest="attack_with_shift",
        action="store_false",
        help="Call attack without tx/ty.",
    )

    # ORB/RANSAC parameters.
    p.add_argument("--orb-reference", choices=["stego", "cover"], default="stego", help="Reference for ORB alignment.")
    p.add_argument("--orb-nfeatures", type=int, default=5000, help="Maximum number of ORB features to retain.")
    p.add_argument("--orb-scale-factor", type=float, default=1.2, help="Pyramid decimation ratio for ORB.")
    p.add_argument("--orb-nlevels", type=int, default=8, help="Number of pyramid levels for ORB.")
    p.add_argument("--orb-edge-threshold", type=int, default=31, help="ORB edge threshold.")
    p.add_argument("--orb-first-level", type=int, default=0, help="ORB first pyramid level.")
    p.add_argument("--orb-wta-k", type=int, default=2, choices=[2, 3, 4], help="Number of points used by BRIEF descriptor; affects Hamming norm.")
    p.add_argument("--orb-score-type", choices=["harris", "fast"], default="harris", help="ORB keypoint ranking score.")
    p.add_argument("--orb-patch-size", type=int, default=31, help="ORB descriptor patch size.")
    p.add_argument("--orb-fast-threshold", type=int, default=20, help="FAST threshold inside ORB.")
    p.add_argument("--min-keypoint-size", type=float, default=5.0)
    p.add_argument("--lowe-ratio", type=float, default=0.85, help="Lowe ratio for binary descriptor KNN matching.")
    p.add_argument("--max-good-matches", type=int, default=800, help="0 means no cap.")
    p.add_argument("--report-max-matches", type=int, default=80, help="How many ORB correspondences to draw in report images. 0 means all.")
    p.add_argument("--min-good-matches", type=int, default=10)
    p.add_argument("--ransac-reproj-threshold", type=float, default=4.0)
    p.add_argument("--ransac-max-iters", type=int, default=5000)
    p.add_argument("--ransac-confidence", type=float, default=0.995)

    # Same default key as watermark_baseline demo.
    p.add_argument("--key-x0", type=float, default=1.0)
    p.add_argument("--key-y0", type=float, default=1.0)
    p.add_argument("--key-z0", type=float, default=1.0)
    p.add_argument("--key-a", type=float, default=15.0)
    p.add_argument("--key-b", type=float, default=15.0)
    p.add_argument("--key-c", type=float, default=15.0)

    return p.parse_args()


def main() -> None:
    args = parse_args()
    cover_path = ensure_image_path(args.cover, "cover")
    watermark_path = ensure_image_path(args.watermark, "watermark")
    dirs = build_run_dirs(args.out_dir, cover_path)

    write_json(dirs["reports"] / "00_pipeline_config.json", vars(args))

    print("[1/5] Встраивание ЦВЗ...")
    cover_rgb, wm_bits, stego_rgb, embed_state, embed_paths = embed_and_save(
        cover_path, watermark_path, dirs, args
    )

    print("[2/5] Геометрическая атака...")
    attacked_path, attack_json_path, attack_report, attack_cmd = call_attack_script(
        embed_paths["stego"], dirs, args
    )

    print("[3/5] ORB-выравнивание...")
    reference_path = embed_paths["stego"] if args.orb_reference == "stego" else cover_path
    aligned_path = dirs["images"] / (attacked_path.stem + "_orb_aligned.bmp")
    matches_path = dirs["debug"] / "orb_matches.jpg"
    report_matches_path = dirs["images"] / "report_orb_matches_original_attacked.jpg"
    report_inliers_path = dirs["images"] / "report_orb_inliers_original_attacked.jpg"
    homography_json_path = dirs["reports"] / "03_orb_alignment_report.json"
    orb_report = align_with_orb(
        attacked_path=attacked_path,
        reference_path=reference_path,
        aligned_path=aligned_path,
        matches_path=matches_path,
        report_matches_path=report_matches_path,
        report_inliers_path=report_inliers_path,
        homography_json_path=homography_json_path,
        args=args,
    )

    print("[4/5] Извлечение ЦВЗ из выровненного изображения...")
    extraction_report = extract_and_evaluate(
        aligned_path=aligned_path,
        state_pickle_path=embed_paths["state_pickle"],
        wm_bits=wm_bits,
        dirs=dirs,
        args=args,
    )

    print("[5/5] Финальный отчет...")
    final_report = {
        "run_dir": str(dirs["root"]),
        "images": {
            "cover": str(cover_path),
            "watermark_original_32": str(embed_paths["wm_original"]),
            "stego": str(embed_paths["stego"]),
            "attacked": str(attacked_path),
            "orb_aligned": str(aligned_path),
            "extracted_watermark": extraction_report["extracted_watermark"],
            "matches_debug": str(matches_path),
            "report_orb_matches_original_attacked": str(report_matches_path),
            "report_orb_inliers_original_attacked": str(report_inliers_path),
        },
        "state": {
            "embed_state_pickle": str(embed_paths["state_pickle"]),
            "embed_state_readable_json": str(embed_paths["state_json"]),
            "key_json": str(embed_paths["key_json"]),
        },
        "reports": {
            "embedding": str(dirs["reports"] / "01_embedding_report.json"),
            "attack": str(attack_json_path),
            "attack_subprocess": str(dirs["reports"] / "02_attack_subprocess_report.json"),
            "orb_alignment": str(homography_json_path),
            "extraction": str(dirs["reports"] / "04_extraction_report.json"),
        },
        "metrics": {
            "psnr_cover_stego": wb.psnr(cover_rgb, stego_rgb),
            "ssim_cover_stego": wb.ssim_rgb(cover_rgb, stego_rgb),
            "BER_after_orb": extraction_report["BER"],
            "NC_after_orb": extraction_report["NC"],
            "bit_accuracy_after_orb": extraction_report["bit_accuracy"],
        },
        "attack_params": {
            "theta": attack_report.get("theta"),
            "sx": attack_report.get("sx"),
            "sy": attack_report.get("sy"),
            "tx": attack_report.get("tx"),
            "ty": attack_report.get("ty"),
            "with_shift": attack_report.get("with_shift"),
        },
        "orb_summary": orb_report.get("orb", {}),
        "attack_cmd": attack_cmd,
    }
    write_json(dirs["root"] / "final_report.json", final_report)

    print("\nГотово.")
    print("Папка результата:", dirs["root"])
    print("BER after ORB:", extraction_report["BER"])
    print("NC after ORB :", extraction_report["NC"])
    print("Aligned image :", aligned_path)
    print("ORB report all matches :", report_matches_path)
    print("ORB report inliers     :", report_inliers_path)
    print("Final report  :", dirs["root"] / "final_report.json")


if __name__ == "__main__":
    main()
