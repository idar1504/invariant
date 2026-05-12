# -*- coding: utf-8 -*-
"""
Batch wrapper for bkf_watermark_full_pipeline.py.

Runs the existing one-image full pipeline for up to N images and builds a table:
image | BER before sync | BER after sync | NC before sync | NC after sync

This wrapper intentionally DOES NOT import MatlabShearLabExtractor directly.
It calls bkf_watermark_full_pipeline.py as a subprocess for each image and
parses each run's final_report.json.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd

IMAGE_EXTS = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}


def ts() -> str:
    return time.strftime("%H:%M:%S")


def log(msg: str) -> None:
    print(f"[{ts()}] {msg}", flush=True)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def list_images(images_dir: Path, max_images: int) -> List[Path]:
    files = [p for p in sorted(images_dir.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    if max_images > 0:
        files = files[:max_images]
    return files


def parse_range(text: str, default: Tuple[float, float]) -> Tuple[float, float]:
    if text is None or str(text).strip() == "":
        return default
    parts = [x.strip() for x in str(text).replace(";", ",").split(",") if x.strip()]
    if len(parts) != 2:
        raise ValueError(f"Range must be 'min,max', got: {text}")
    a, b = float(parts[0]), float(parts[1])
    if a > b:
        a, b = b, a
    return a, b


def build_attack_args(args: argparse.Namespace) -> List[str]:
    """Translate wrapper attack settings to one-image pipeline arguments."""
    out: List[str] = []

    if args.attack_mode == "fixed":
        out.extend(["--theta", str(float(args.theta))])
        out.extend(["--sx", str(float(args.sx))])
        out.extend(["--sy", str(float(args.sy))])

        # Full pipeline only passes tx/ty to the attack script when --attack-with-shift is set.
        if args.attack_with_shift or abs(float(args.tx)) > 1e-12 or abs(float(args.ty)) > 1e-12:
            out.append("--attack-with-shift")
            out.extend(["--tx", str(float(args.tx))])
            out.extend(["--ty", str(float(args.ty))])
        else:
            out.append("--no-attack-shift")

    else:
        theta_min, theta_max = parse_range(args.theta_range, (-20.0, 20.0))
        sx_min, sx_max = parse_range(args.sx_range, (0.85, 1.15))
        sy_min, sy_max = parse_range(args.sy_range, (0.85, 1.15))
        tx_min, tx_max = parse_range(args.tx_range, (0.0, 0.0))
        ty_min, ty_max = parse_range(args.ty_range, (0.0, 0.0))

        out.extend(["--theta-min", str(theta_min), "--theta-max", str(theta_max)])
        out.extend(["--sx-min", str(sx_min), "--sx-max", str(sx_max)])
        out.extend(["--sy-min", str(sy_min), "--sy-max", str(sy_max)])

        if args.attack_with_shift or abs(tx_min) > 1e-12 or abs(tx_max) > 1e-12 or abs(ty_min) > 1e-12 or abs(ty_max) > 1e-12:
            out.append("--attack-with-shift")
            out.extend(["--tx-min", str(tx_min), "--tx-max", str(tx_max)])
            out.extend(["--ty-min", str(ty_min), "--ty-max", str(ty_max)])
        else:
            out.append("--no-attack-shift")

    if args.seed is not None:
        out.extend(["--seed", str(int(args.seed))])

    return out


def read_final_report(run_dir: Path) -> Dict[str, Any]:
    report_path = run_dir / "final_report.json"
    if not report_path.exists():
        raise FileNotFoundError(f"final_report.json not found: {report_path}")
    with open(report_path, "r", encoding="utf-8") as f:
        return json.load(f)


def process_one(idx: int, image_path: Path, args: argparse.Namespace, passthrough: List[str]) -> Dict[str, Any]:
    stem_safe = image_path.stem.replace(" ", "_")
    run_dir = ensure_dir(args.out_dir / "per_image" / f"{idx:03d}_{stem_safe}")
    logs_dir = ensure_dir(args.out_dir / "logs")

    cmd = [
        sys.executable,
        str(args.pipeline_script),
        "--cover", str(image_path),
        "--watermark", str(args.watermark),
        "--model", str(args.model),
        "--out-dir", str(run_dir),
    ]
    cmd.extend(build_attack_args(args))
    cmd.extend(passthrough)

    log(f"[{idx}] start: {image_path.name}")
    t0 = time.perf_counter()
    completed = subprocess.run(
        cmd,
        cwd=str(args.pipeline_script.parent),
        text=True,
        capture_output=True,
    )

    stdout_path = logs_dir / f"{idx:03d}_{stem_safe}_stdout.txt"
    stderr_path = logs_dir / f"{idx:03d}_{stem_safe}_stderr.txt"
    cmd_path = logs_dir / f"{idx:03d}_{stem_safe}_cmd.json"

    stdout_path.write_text(completed.stdout or "", encoding="utf-8")
    stderr_path.write_text(completed.stderr or "", encoding="utf-8")
    cmd_path.write_text(json.dumps({"cmd": cmd, "returncode": completed.returncode}, ensure_ascii=False, indent=2), encoding="utf-8")

    elapsed = time.perf_counter() - t0

    if completed.returncode != 0:
        err = f"pipeline failed with code {completed.returncode}; see {stderr_path}"
        log(f"[{idx}] ERROR: {err}")
        if args.stop_on_error:
            raise RuntimeError(err)
        return {
            "image": image_path.name,
            "ber_before_sync": np.nan,
            "ber_after_sync": np.nan,
            "nc_before_sync": np.nan,
            "nc_after_sync": np.nan,
            "status": "error",
            "error": err,
            "run_dir": str(run_dir),
            "stdout_log": str(stdout_path),
            "stderr_log": str(stderr_path),
            "elapsed_sec": elapsed,
        }

    try:
        report = read_final_report(run_dir)
        metrics = report.get("metrics", {})
        attack = report.get("attack_params", {})
        pred = report.get("bkf_prediction", {}).get("predicted_params_raw", {}) or {}
        used = report.get("bkf_prediction", {}).get("correction_params_used", {}) or {}
        images = report.get("images", {})

        row = {
            "image": image_path.name,
            "ber_before_sync": metrics.get("BER_before_bkf", np.nan),
            "ber_after_sync": metrics.get("BER_after_bkf", np.nan),
            "nc_before_sync": metrics.get("NC_before_bkf", np.nan),
            "nc_after_sync": metrics.get("NC_after_bkf", np.nan),
            "psnr_attacked_vs_stego": metrics.get("psnr_attacked_vs_stego", np.nan),
            "psnr_corrected_vs_stego": metrics.get("psnr_corrected_vs_stego", np.nan),
            "attack_theta": attack.get("theta", np.nan),
            "attack_sx": attack.get("sx", np.nan),
            "attack_sy": attack.get("sy", np.nan),
            "attack_tx": attack.get("tx", np.nan),
            "attack_ty": attack.get("ty", np.nan),
            "pred_theta": pred.get("theta", np.nan),
            "pred_sx": pred.get("sx", np.nan),
            "pred_sy": pred.get("sy", np.nan),
            "pred_tx": pred.get("tx", np.nan),
            "pred_ty": pred.get("ty", np.nan),
            "used_theta": used.get("theta", np.nan),
            "used_sx": used.get("sx", np.nan),
            "used_sy": used.get("sy", np.nan),
            "used_tx": used.get("tx", np.nan),
            "used_ty": used.get("ty", np.nan),
            "stego_path": images.get("stego", ""),
            "attacked_path": images.get("attacked", ""),
            "corrected_path": images.get("bkf_corrected", ""),
            "run_dir": str(run_dir),
            "stdout_log": str(stdout_path),
            "stderr_log": str(stderr_path),
            "elapsed_sec": elapsed,
            "status": "ok",
            "error": "",
        }
        log(
            f"[{idx}] ok: BER {row['ber_before_sync']:.6f} -> {row['ber_after_sync']:.6f}; "
            f"NC {row['nc_before_sync']:.6f} -> {row['nc_after_sync']:.6f}; {elapsed:.1f}s"
        )
        return row

    except Exception as exc:
        err = f"report parse error: {type(exc).__name__}: {exc}"
        log(f"[{idx}] ERROR: {err}")
        if args.profile:
            traceback.print_exc()
        if args.stop_on_error:
            raise
        return {
            "image": image_path.name,
            "ber_before_sync": np.nan,
            "ber_after_sync": np.nan,
            "nc_before_sync": np.nan,
            "nc_after_sync": np.nan,
            "status": "error",
            "error": err,
            "run_dir": str(run_dir),
            "stdout_log": str(stdout_path),
            "stderr_log": str(stderr_path),
            "elapsed_sec": elapsed,
        }


def parse_args() -> Tuple[argparse.Namespace, List[str]]:
    p = argparse.ArgumentParser(
        description="Run bkf_watermark_full_pipeline.py over a directory and summarize BER/NC before/after synchronization."
    )
    p.add_argument("--images-dir", required=True, type=Path, help="Directory with cover images.")
    p.add_argument("--watermark", required=True, type=Path, help="Watermark image.")
    p.add_argument("--model", required=True, type=Path, help="Saved joblib model for BKF resynchronization.")
    p.add_argument("--out-dir", default=Path("batch_pipeline_results"), type=Path)
    p.add_argument("--max-images", type=int, default=30)
    p.add_argument("--pipeline-script", default=Path("bkf_watermark_full_pipeline.py"), type=Path)

    # Compatibility with the previous batch command style.
    p.add_argument("--attack-mode", choices=["fixed", "random"], default="fixed")
    p.add_argument("--theta", type=float, default=12.0)
    p.add_argument("--sx", type=float, default=1.15)
    p.add_argument("--sy", type=float, default=0.90)
    p.add_argument("--tx", type=float, default=0.0)
    p.add_argument("--ty", type=float, default=0.0)
    p.add_argument("--theta-range", default="-20,20")
    p.add_argument("--sx-range", default="0.85,1.15")
    p.add_argument("--sy-range", default="0.85,1.15")
    p.add_argument("--tx-range", default="0,0")
    p.add_argument("--ty-range", default="0,0")
    p.add_argument("--attack-with-shift", action="store_true")
    p.add_argument("--seed", type=int, default=None)

    p.add_argument("--stop-on-error", action="store_true")
    p.add_argument("--make-zip", action="store_true")
    p.add_argument("--profile", action="store_true")

    args, passthrough = p.parse_known_args()
    return args, passthrough


def main() -> None:
    args, passthrough = parse_args()

    args.images_dir = args.images_dir.resolve()
    args.watermark = args.watermark.resolve()
    args.model = args.model.resolve()
    args.out_dir = args.out_dir.resolve()

    if not args.pipeline_script.is_absolute():
        args.pipeline_script = (Path.cwd() / args.pipeline_script).resolve()
    else:
        args.pipeline_script = args.pipeline_script.resolve()

    if not args.images_dir.exists():
        raise SystemExit(f"Images directory not found: {args.images_dir}")
    if not args.watermark.exists():
        raise SystemExit(f"Watermark not found: {args.watermark}")
    if not args.model.exists():
        raise SystemExit(f"Model not found: {args.model}")
    if not args.pipeline_script.exists():
        raise SystemExit(f"Pipeline script not found: {args.pipeline_script}")

    ensure_dir(args.out_dir)

    images = list_images(args.images_dir, args.max_images)
    if not images:
        raise SystemExit(f"No images found in: {args.images_dir}")

    log(f"Images directory: {args.images_dir}")
    log(f"Found images: {len(images)}")
    log(f"Watermark: {args.watermark}")
    log(f"Model: {args.model}")
    log(f"Pipeline script: {args.pipeline_script}")
    log(f"Output: {args.out_dir}")
    log(f"Passthrough args to one-image pipeline: {' '.join(passthrough)}")

    rows: List[Dict[str, Any]] = []
    for idx, image_path in enumerate(images, start=1):
        row = process_one(idx, image_path, args, passthrough)
        rows.append(row)

    df = pd.DataFrame(rows)
    required_first = ["image", "ber_before_sync", "ber_after_sync", "nc_before_sync", "nc_after_sync"]
    rest = [c for c in df.columns if c not in required_first]
    df = df[[c for c in required_first if c in df.columns] + rest]

    csv_path = args.out_dir / "batch_ber_nc_results.csv"
    xlsx_path = args.out_dir / "batch_ber_nc_results.xlsx"
    json_path = args.out_dir / "batch_ber_nc_results.json"

    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    df.to_excel(xlsx_path, index=False)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    log("Done.")
    log(f"CSV : {csv_path}")
    log(f"XLSX: {xlsx_path}")
    log(f"JSON: {json_path}")

    print("\nSummary table:")
    print(df[required_first].to_string(index=False))

    if args.make_zip:
        zip_path = args.out_dir / "batch_full_pipeline_results.zip"
        if zip_path.exists():
            zip_path.unlink()
        shutil.make_archive(str(zip_path.with_suffix("")), "zip", root_dir=args.out_dir)
        log(f"ZIP : {zip_path}")


if __name__ == "__main__":
    main()
