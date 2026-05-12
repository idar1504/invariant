# -*- coding: utf-8 -*-
"""
Full BKF/NSST synchronization pipeline for watermark_baseline.py:

1) embed watermark into cover image using watermark_baseline.py;
2) save stego image and extraction state/key;
3) call generate_single_rst_attack_optional_shift.py;
4) compute BKF/Y/NSST logratio features through MATLAB ShearLab backend;
5) predict geometric parameters with saved joblib model;
6) inverse-correct attacked image using predicted theta/sx/sy and, optionally, tx/ty;
7) extract watermark before and after BKF resynchronization;
8) compute BER/NC/PSNR and save all artifacts in a separate run folder.

Expected files in the same directory:
    watermark_baseline.py
    generate_single_rst_attack_optional_shift.py
    resync_with_matlab_bkf_model_no_shift.py  (preferred)
    extract_bkf_y_nsst_vector_shearlab.m
    bkf_y_nsst_fls_svm_like_models.joblib

Default behavior for this BKF pipeline:
    - attack without tx/ty;
    - do not use predicted tx/ty during inverse correction.

This is intentional because translation prediction was empirically unstable.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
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
        "Положи bkf_watermark_full_pipeline.py рядом с watermark_baseline.py. "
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


def ensure_file_path(path: str | Path, name: str) -> Path:
    p = Path(path).resolve()
    if not p.exists():
        raise FileNotFoundError("%s not found: %s" % (name, p))
    if not p.is_file():
        raise ValueError("%s must be a file: %s" % (name, p))
    return p


def to_jsonable(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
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


def save_watermark_bits(path: str | Path, bits: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(path), (bits.astype(np.uint8) * 255))
    if not ok:
        raise IOError("cv2.imwrite failed: %s" % path)


def build_run_dirs(out_dir: Optional[str], cover_path: Path) -> Dict[str, Path]:
    if out_dir:
        root = Path(out_dir).resolve()
    else:
        root = (Path("outputs") / ("bkf_pipeline_" + cover_path.stem + "_" + now_stamp())).resolve()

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


def resolve_attack_script(args: argparse.Namespace) -> Path:
    if args.attack_script:
        p = Path(args.attack_script)
        if not p.is_absolute():
            p = (SCRIPT_DIR / p).resolve()
    else:
        p = (SCRIPT_DIR / "generate_single_rst_attack_optional_shift.py").resolve()
        if not p.exists():
            p = (SCRIPT_DIR / "generate_single_rst_attack_no_shift.py").resolve()
    return ensure_file_path(p, "attack_script")


def resolve_bkf_resync_module(args: argparse.Namespace):
    candidates: List[Path] = []
    if args.bkf_resync_module:
        p = Path(args.bkf_resync_module)
        if not p.is_absolute():
            p = (SCRIPT_DIR / p).resolve()
        candidates.append(p)
    else:
        candidates.extend([
            SCRIPT_DIR / "resync_with_matlab_bkf_model_no_shift.py",
            SCRIPT_DIR / "resync_with_matlab_bkf_model_v3_no_resize.py",
            SCRIPT_DIR / "resync_with_matlab_bkf_model.py",
        ])

    module_path = None
    for c in candidates:
        if c.exists() and c.is_file():
            module_path = c.resolve()
            break
    if module_path is None:
        raise FileNotFoundError(
            "BKF resync module not found. Put resync_with_matlab_bkf_model_no_shift.py near this script "
            "or pass --bkf-resync-module."
        )

    spec = importlib.util.spec_from_file_location("bkf_resync_backend", str(module_path))
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot import BKF backend: %s" % module_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[attr-defined]
    return mod, module_path


def add_optional_float(cmd: List[str], name: str, value: Optional[float]) -> None:
    if value is not None:
        cmd.extend([name, str(float(value))])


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

    try:
        ssim_value = wb.ssim_rgb(cover_rgb, stego_rgb)
    except Exception:
        ssim_value = None

    embed_report = {
        "cover_image": str(cover_path),
        "watermark_image": str(watermark_path),
        "stego_image": str(stego_path),
        "state_pickle": str(state_path),
        "delta": float(args.delta),
        "psnr_cover_stego": wb.psnr(cover_rgb, stego_rgb),
        "ssim_cover_stego": ssim_value,
        "transform_used": "DTCWT" if embed_state.get("prefer_dtcwt_used") else "PyWavelets(DWT fallback)",
    }
    write_json(dirs["reports"] / "01_embedding_report.json", embed_report)

    paths: Dict[str, Path] = {
        "stego": stego_path,
        "wm_original": wm_original_path,
        "state_pickle": state_path,
        "state_json": state_json_path,
        "key_json": key_json_path,
    }
    return cover_rgb, wm_bits, stego_rgb, embed_state, paths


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
    ensure_image_path(attacked_path, "attacked_image")
    return attacked_path, attack_json_path, attack_report, cmd


def extract_and_evaluate(
    image_path: Path,
    state_pickle_path: Path,
    wm_bits: np.ndarray,
    out_watermark_path: Path,
    report_path: Path,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    image_rgb = wb._read_image_rgb(str(image_path))
    saved_state = load_pickle(state_pickle_path)
    extracted = wb.extract_watermark(image_rgb, saved_state, prefer_dtcwt=not args.no_dtcwt)

    save_watermark_bits(out_watermark_path, extracted)

    ber_value = wb.ber(wm_bits, extracted)
    report = {
        "image": str(image_path),
        "state_pickle_used": str(state_pickle_path),
        "extracted_watermark": str(out_watermark_path),
        "BER": ber_value,
        "NC": wb.nc(wm_bits, extracted),
        "bit_accuracy": 1.0 - ber_value,
    }
    write_json(report_path, report)
    return report


def make_backend_args(args: argparse.Namespace) -> argparse.Namespace:
    """Build a minimal Namespace compatible with resync_with_matlab_bkf_model_*.py backend."""
    return argparse.Namespace(
        nscales=int(args.nscales),
        shear_levels=str(args.shear_levels),
        use_gpu=bool(args.use_gpu),
        desired_level=int(args.desired_level),
        selection_mode=str(args.selection_mode),
        no_normalize01=bool(args.no_normalize01),
        no_cache_system=bool(args.no_cache_system),
        matlab_verbose=bool(args.matlab_verbose),
        trim_quantile=args.trim_quantile,
        manual_indices0=str(args.manual_indices0),
        manual_indices1=str(args.manual_indices1),
        shearlab_dir=str(args.shearlab_dir or ""),
    )


def run_bkf_resync(
    attacked_path: Path,
    reference_path: Path,
    model_path: Path,
    corrected_path: Path,
    dirs: Dict[str, Path],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    bkf, bkf_module_path = resolve_bkf_resync_module(args)
    backend_args = make_backend_args(args)

    extractor = bkf.MatlabShearLabExtractor(args.matlab_code_dir, args.shearlab_dir, profile=bool(args.profile))
    try:
        ref_vec = extractor.compute_vector(reference_path, backend_args, stage="matlab_features_reference")
        att_vec = extractor.compute_vector(attacked_path, backend_args, stage="matlab_features_attacked")
    finally:
        extractor.close()

    features = bkf.make_logratio_features(att_vec, ref_vec)
    pred, feature_cols, target_cols = bkf.predict_params_from_bundle(model_path, features)

    correction_params = dict(pred)
    if not args.use_predicted_shift:
        correction_params["tx"] = float(args.fixed_tx)
        correction_params["ty"] = float(args.fixed_ty)

    attacked_rgb = bkf.load_rgb(attacked_path)
    reference_rgb = bkf.load_rgb(reference_path)
    reference_hw = reference_rgb.shape[:2]

    if args.inverse_mode == "affine":
        corrected_rgb = bkf.inverse_affine_correction(attacked_rgb, correction_params, reference_hw)
    else:
        corrected_rgb = bkf.inverse_sequential_correction(attacked_rgb, correction_params, reference_hw)

    corrected_rgb = bkf.force_canvas_size(corrected_rgb, reference_hw)
    bkf.save_rgb(corrected_path, corrected_rgb)

    report = {
        "bkf_backend_module": str(bkf_module_path),
        "attacked_image": str(attacked_path),
        "reference_image": str(reference_path),
        "reference_hw": list(reference_hw),
        "out_corrected": str(corrected_path),
        "model": str(model_path),
        "inverse_mode": args.inverse_mode,
        "raw_feature_order": getattr(bkf, "RAW_FEATURE_ORDER", []),
        "logratio_feature_order": getattr(bkf, "LOGRATIO_FEATURE_ORDER", []),
        "model_feature_cols": feature_cols,
        "target_cols": target_cols,
        "reference_raw_vector": ref_vec,
        "attacked_raw_vector": att_vec,
        "logratio_features": features,
        "predicted_params_raw": pred,
        "correction_params_used": correction_params,
        "use_predicted_shift": bool(args.use_predicted_shift),
        "psnr_attacked_vs_reference": bkf.psnr_rgb(reference_rgb, bkf.force_canvas_size(attacked_rgb, reference_hw)),
        "psnr_corrected_vs_reference": bkf.psnr_rgb(reference_rgb, corrected_rgb),
        "matlab_params": {
            "matlab_code_dir": str(args.matlab_code_dir or ""),
            "shearlab_dir": str(args.shearlab_dir or ""),
            "nscales": int(args.nscales),
            "shear_levels": str(args.shear_levels),
            "desired_level": int(args.desired_level),
            "selection_mode": str(args.selection_mode),
            "manual_indices0": str(args.manual_indices0),
            "manual_indices1": str(args.manual_indices1),
            "trim_quantile": args.trim_quantile,
            "normalize01": not bool(args.no_normalize01),
            "cache_system": not bool(args.no_cache_system),
            "use_gpu": bool(args.use_gpu),
        },
    }
    write_json(dirs["reports"] / "03_bkf_resync_report.json", report)
    return report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Embed watermark -> attack -> BKF/NSST MATLAB model resync -> extract watermark -> evaluate BER."
    )

    p.add_argument("--cover", required=True, help="Original cover image path.")
    p.add_argument("--watermark", required=True, help="Watermark image path. It will be resized/binarized to 32x32.")
    p.add_argument("--model", default="bkf_y_nsst_fls_svm_like_models.joblib", help="Saved BKF synchronization model bundle.")
    p.add_argument("--out-dir", default="", help="Output run folder. Default: outputs/bkf_pipeline_<cover>_<timestamp>.")

    p.add_argument("--attack-script", default="", help="Path to attack script. Default: generate_single_rst_attack_optional_shift.py next to this script.")
    p.add_argument("--bkf-resync-module", default="", help="Path to resync_with_matlab_bkf_model_no_shift.py backend. Default: auto-search next to this script.")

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
        default=False,
        help="Call attack with tx/ty. Default for BKF pipeline: disabled.",
    )
    shift_group.add_argument(
        "--no-attack-shift",
        dest="attack_with_shift",
        action="store_false",
        help="Call attack without tx/ty. This is the default.",
    )

    # MATLAB/BKF extraction parameters.
    p.add_argument("--matlab-code-dir", default="", help="Folder with extract_bkf_y_nsst_vector_shearlab.m.")
    p.add_argument("--shearlab-dir", default="", help="Path to ShearLab. Not needed if MATLAB path already contains it.")
    p.add_argument("--nscales", type=int, default=2)
    p.add_argument("--shear-levels", default="", help="Optional shear levels, e.g. 1,2.")
    p.add_argument("--desired-level", type=int, default=2)
    p.add_argument("--selection-mode", choices=["spread", "first", "energy"], default="spread")
    p.add_argument("--manual-indices0", default="6,8,13,15", help="Zero-based subband indices. Default: 6,8,13,15.")
    p.add_argument("--manual-indices1", default="", help="MATLAB one-based subband indices. Do not use with --manual-indices0.")
    p.add_argument("--trim-quantile", type=float, default=None)
    p.add_argument("--no-normalize01", action="store_true")
    p.add_argument("--no-cache-system", action="store_true")
    p.add_argument("--use-gpu", action="store_true")
    p.add_argument("--matlab-verbose", action="store_true")
    p.add_argument("--profile", action="store_true")

    p.add_argument("--inverse-mode", choices=["sequential", "affine"], default="sequential")
    p.add_argument(
        "--use-predicted-shift",
        action="store_true",
        help="Use predicted tx/ty during inverse correction. Default: tx=0 and ty=0.",
    )
    p.add_argument("--fixed-tx", type=float, default=0.0, help="Fixed tx used when --use-predicted-shift is not set.")
    p.add_argument("--fixed-ty", type=float, default=0.0, help="Fixed ty used when --use-predicted-shift is not set.")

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
    model_path = ensure_file_path(args.model, "model")
    dirs = build_run_dirs(args.out_dir, cover_path)

    write_json(dirs["reports"] / "00_pipeline_config.json", vars(args))

    print("[1/6] Встраивание ЦВЗ...")
    cover_rgb, wm_bits, stego_rgb, embed_state, embed_paths = embed_and_save(
        cover_path, watermark_path, dirs, args
    )

    print("[2/6] Геометрическая атака...")
    attacked_path, attack_json_path, attack_report, attack_cmd = call_attack_script(
        embed_paths["stego"], dirs, args
    )

    print("[3/6] Извлечение ЦВЗ без ресинхронизации...")
    before_report = extract_and_evaluate(
        image_path=attacked_path,
        state_pickle_path=embed_paths["state_pickle"],
        wm_bits=wm_bits,
        out_watermark_path=dirs["images"] / "watermark_extracted_before_bkf.png",
        report_path=dirs["reports"] / "03a_extraction_before_bkf_report.json",
        args=args,
    )

    print("[4/6] BKF/NSST ресинхронизация через MATLAB + сохраненную модель...")
    corrected_path = dirs["images"] / (attacked_path.stem + "_bkf_corrected.bmp")
    bkf_report = run_bkf_resync(
        attacked_path=attacked_path,
        reference_path=embed_paths["stego"],
        model_path=model_path,
        corrected_path=corrected_path,
        dirs=dirs,
        args=args,
    )

    print("[5/6] Извлечение ЦВЗ после BKF-ресинхронизации...")
    after_report = extract_and_evaluate(
        image_path=corrected_path,
        state_pickle_path=embed_paths["state_pickle"],
        wm_bits=wm_bits,
        out_watermark_path=dirs["images"] / "watermark_extracted_after_bkf.png",
        report_path=dirs["reports"] / "04_extraction_after_bkf_report.json",
        args=args,
    )

    print("[6/6] Финальный отчет...")
    try:
        ssim_value = wb.ssim_rgb(cover_rgb, stego_rgb)
    except Exception:
        ssim_value = None

    final_report = {
        "run_dir": str(dirs["root"]),
        "images": {
            "cover": str(cover_path),
            "watermark_original_32": str(embed_paths["wm_original"]),
            "stego": str(embed_paths["stego"]),
            "attacked": str(attacked_path),
            "bkf_corrected": str(corrected_path),
            "extracted_before_bkf": before_report["extracted_watermark"],
            "extracted_after_bkf": after_report["extracted_watermark"],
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
            "extraction_before_bkf": str(dirs["reports"] / "03a_extraction_before_bkf_report.json"),
            "bkf_resync": str(dirs["reports"] / "03_bkf_resync_report.json"),
            "extraction_after_bkf": str(dirs["reports"] / "04_extraction_after_bkf_report.json"),
        },
        "metrics": {
            "psnr_cover_stego": wb.psnr(cover_rgb, stego_rgb),
            "ssim_cover_stego": ssim_value,
            "psnr_attacked_vs_stego": bkf_report.get("psnr_attacked_vs_reference"),
            "psnr_corrected_vs_stego": bkf_report.get("psnr_corrected_vs_reference"),
            "BER_before_bkf": before_report["BER"],
            "NC_before_bkf": before_report["NC"],
            "bit_accuracy_before_bkf": before_report["bit_accuracy"],
            "BER_after_bkf": after_report["BER"],
            "NC_after_bkf": after_report["NC"],
            "bit_accuracy_after_bkf": after_report["bit_accuracy"],
        },
        "attack_params": {
            "theta": attack_report.get("theta"),
            "sx": attack_report.get("sx"),
            "sy": attack_report.get("sy"),
            "tx": attack_report.get("tx"),
            "ty": attack_report.get("ty"),
            "with_shift": attack_report.get("with_shift"),
        },
        "bkf_prediction": {
            "predicted_params_raw": bkf_report.get("predicted_params_raw"),
            "correction_params_used": bkf_report.get("correction_params_used"),
            "use_predicted_shift": bkf_report.get("use_predicted_shift"),
        },
        "attack_cmd": attack_cmd,
    }
    write_json(dirs["root"] / "final_report.json", final_report)

    print("\nГотово.")
    print("Папка результата:", dirs["root"])
    print("BER before BKF:", before_report["BER"])
    print("BER after BKF :", after_report["BER"])
    print("NC before BKF :", before_report["NC"])
    print("NC after BKF  :", after_report["NC"])
    print("Corrected image:", corrected_path)
    print("Final report:", dirs["root"] / "final_report.json")


if __name__ == "__main__":
    main()
