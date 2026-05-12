# -*- coding: utf-8 -*-
"""
Batch runner for SIFT and ORB watermark synchronization pipelines.

Назначение:
1) взять до N изображений из указанной директории;
2) для каждого изображения последовательно запустить два пайплайна:
   - sift_watermark_full_pipeline_with_report_matches.py;
   - orb_watermark_full_pipeline_with_report_matches.py;
3) собрать final_report.json из каждого запуска;
4) сформировать итоговые таблицы с метриками и средними значениями.

Пример запуска из директории проекта:
    python run_sift_orb_batch.py ^
        --images-dir .\data\cover ^
        --watermark .\data\hse.png ^
        --sift-script .\sift_watermark_full_pipeline_with_report_matches.py ^
        --orb-script .\orb_watermark_full_pipeline_with_report_matches.py ^
        --out-dir .\outputs\batch_sift_orb_30 ^
        --limit 30

Можно передавать общие параметры дочерним скриптам после "--":
    python run_sift_orb_batch.py --images-dir .\data\cover --watermark .\data\hse.png --limit 30 -- ^
        --delta 80 --theta-min -20 --theta-max 20 --attack-with-shift

Важно:
- По умолчанию для SIFT и ORB на одном и том же изображении передаётся один и тот же seed,
  чтобы атака была сопоставимой.
- Если вручную передать --seed в дополнительных аргументах, скрипт не будет добавлять свой seed.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

IMAGE_EXTS = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}

DETAIL_COLUMNS = [
    "image_index",
    "image_file",
    "image_stem",
    "method",
    "status",
    "returncode",
    "run_dir",
    "theta",
    "sx",
    "sy",
    "tx",
    "ty",
    "with_shift",
    "psnr_cover_stego",
    "ssim_cover_stego",
    "BER_after_alignment",
    "NC_after_alignment",
    "bit_accuracy_after_alignment",
    "raw_keypoints_reference",
    "raw_keypoints_attacked",
    "filtered_keypoints_reference",
    "filtered_keypoints_attacked",
    "good_matches",
    "inliers",
    "inlier_ratio",
    "reprojection_mean_inliers_px",
    "reprojection_median_inliers_px",
    "reprojection_rmse_inliers_px",
    "reprojection_min_inliers_px",
    "reprojection_max_inliers_px",
    "aligned_image",
    "matches_report_image",
    "inliers_report_image",
    "final_report_json",
    "stdout_log",
    "stderr_log",
    "error",
]

NUMERIC_MEAN_COLUMNS = [
    "psnr_cover_stego",
    "ssim_cover_stego",
    "BER_after_alignment",
    "NC_after_alignment",
    "bit_accuracy_after_alignment",
    "raw_keypoints_reference",
    "raw_keypoints_attacked",
    "filtered_keypoints_reference",
    "filtered_keypoints_attacked",
    "good_matches",
    "inliers",
    "inlier_ratio",
    "reprojection_mean_inliers_px",
    "reprojection_median_inliers_px",
    "reprojection_rmse_inliers_px",
    "reprojection_min_inliers_px",
    "reprojection_max_inliers_px",
]

CONTROLLED_CHILD_OPTIONS = {
    "--cover",
    "--watermark",
    "--out-dir",
}


def now_stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def natural_key(path: Path) -> List[Any]:
    parts = re.split(r"(\d+)", path.name.lower())
    out: List[Any] = []
    for p in parts:
        if p.isdigit():
            out.append(int(p))
        else:
            out.append(p)
    return out


def is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTS


def collect_images(images_dir: Path, limit: int, recursive: bool) -> List[Path]:
    if not images_dir.exists():
        raise FileNotFoundError(f"images-dir not found: {images_dir}")
    if not images_dir.is_dir():
        raise NotADirectoryError(f"images-dir is not a directory: {images_dir}")

    iterator: Iterable[Path] = images_dir.rglob("*") if recursive else images_dir.iterdir()
    images = sorted([p.resolve() for p in iterator if is_image(p)], key=natural_key)
    if limit > 0:
        images = images[:limit]
    return images


def ensure_file(path: Path, label: str) -> Path:
    p = path.resolve()
    if not p.exists():
        raise FileNotFoundError(f"{label} not found: {p}")
    if not p.is_file():
        raise ValueError(f"{label} is not a file: {p}")
    return p


def read_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def get_nested(d: Dict[str, Any], *keys: str, default: Any = None) -> Any:
    cur: Any = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def to_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool):
        return float(int(value))
    try:
        x = float(value)
    except Exception:
        return None
    if math.isnan(x) or math.isinf(x):
        return None
    return x


def has_option(args: Sequence[str], option: str) -> bool:
    return any(a == option or a.startswith(option + "=") for a in args)


def validate_child_args(child_args: Sequence[str]) -> None:
    for i, arg in enumerate(child_args):
        if arg in CONTROLLED_CHILD_OPTIONS:
            raise ValueError(
                f"Дополнительный аргумент {arg} нельзя передавать дочернему скрипту: "
                "он задаётся batch-скриптом автоматически."
            )
        for opt in CONTROLLED_CHILD_OPTIONS:
            if arg.startswith(opt + "="):
                raise ValueError(
                    f"Дополнительный аргумент {arg} нельзя передавать дочернему скрипту: "
                    "он задаётся batch-скриптом автоматически."
                )


def write_csv(path: Path, rows: List[Dict[str, Any]], columns: Sequence[str], delimiter: str = ";") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(columns), delimiter=delimiter, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def save_console_logs(run_dir: Path, completed: subprocess.CompletedProcess[str]) -> Tuple[Path, Path]:
    run_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = run_dir / "batch_stdout.txt"
    stderr_path = run_dir / "batch_stderr.txt"
    stdout_path.write_text(completed.stdout or "", encoding="utf-8", errors="replace")
    stderr_path.write_text(completed.stderr or "", encoding="utf-8", errors="replace")
    return stdout_path, stderr_path


def metric_key(method: str, metric: str) -> str:
    # final_report stores BER_after_sift / BER_after_orb etc.
    return f"{metric}_after_{method}"


def method_prefix_keys(method: str) -> Dict[str, str]:
    return {
        "aligned": f"{method}_aligned",
        "matches": f"report_{method}_matches_original_attacked",
        "inliers": f"report_{method}_inliers_original_attacked",
    }


def row_from_final_report(
    *,
    image_index: int,
    image_path: Path,
    method: str,
    returncode: int,
    run_dir: Path,
    final_report_path: Path,
    stdout_log: Path,
    stderr_log: Path,
) -> Dict[str, Any]:
    report = read_json(final_report_path)
    metrics = report.get("metrics", {})
    attack = report.get("attack_params", {})
    summary = report.get(f"{method}_summary", {})
    images = report.get("images", {})
    reproj_in = get_nested(summary, "reprojection_error_px", "inliers", default={}) or {}
    img_keys = method_prefix_keys(method)

    row: Dict[str, Any] = {
        "image_index": image_index,
        "image_file": str(image_path),
        "image_stem": image_path.stem,
        "method": method.upper(),
        "status": "ok",
        "returncode": returncode,
        "run_dir": str(run_dir),
        "theta": attack.get("theta"),
        "sx": attack.get("sx"),
        "sy": attack.get("sy"),
        "tx": attack.get("tx"),
        "ty": attack.get("ty"),
        "with_shift": attack.get("with_shift"),
        "psnr_cover_stego": metrics.get("psnr_cover_stego"),
        "ssim_cover_stego": metrics.get("ssim_cover_stego"),
        "BER_after_alignment": metrics.get(metric_key(method, "BER")),
        "NC_after_alignment": metrics.get(metric_key(method, "NC")),
        "bit_accuracy_after_alignment": metrics.get(metric_key(method, "bit_accuracy")),
        "raw_keypoints_reference": summary.get("raw_keypoints_reference"),
        "raw_keypoints_attacked": summary.get("raw_keypoints_attacked"),
        "filtered_keypoints_reference": summary.get("filtered_keypoints_reference"),
        "filtered_keypoints_attacked": summary.get("filtered_keypoints_attacked"),
        "good_matches": summary.get("good_matches"),
        "inliers": summary.get("inliers"),
        "inlier_ratio": summary.get("inlier_ratio"),
        "reprojection_mean_inliers_px": reproj_in.get("mean"),
        "reprojection_median_inliers_px": reproj_in.get("median"),
        "reprojection_rmse_inliers_px": reproj_in.get("rmse"),
        "reprojection_min_inliers_px": reproj_in.get("min"),
        "reprojection_max_inliers_px": reproj_in.get("max"),
        "aligned_image": images.get(img_keys["aligned"]),
        "matches_report_image": images.get(img_keys["matches"]),
        "inliers_report_image": images.get(img_keys["inliers"]),
        "final_report_json": str(final_report_path),
        "stdout_log": str(stdout_log),
        "stderr_log": str(stderr_log),
        "error": "",
    }
    return row


def failed_row(
    *,
    image_index: int,
    image_path: Path,
    method: str,
    returncode: Optional[int],
    run_dir: Path,
    stdout_log: Optional[Path],
    stderr_log: Optional[Path],
    error: str,
) -> Dict[str, Any]:
    row = {col: "" for col in DETAIL_COLUMNS}
    row.update({
        "image_index": image_index,
        "image_file": str(image_path),
        "image_stem": image_path.stem,
        "method": method.upper(),
        "status": "failed",
        "returncode": "" if returncode is None else returncode,
        "run_dir": str(run_dir),
        "stdout_log": "" if stdout_log is None else str(stdout_log),
        "stderr_log": "" if stderr_log is None else str(stderr_log),
        "error": error,
    })
    return row


def build_child_cmd(
    *,
    python_exe: str,
    script_path: Path,
    image_path: Path,
    watermark_path: Path,
    run_dir: Path,
    child_args: Sequence[str],
    seed: Optional[int],
) -> List[str]:
    cmd = [
        python_exe,
        str(script_path),
        "--cover",
        str(image_path),
        "--watermark",
        str(watermark_path),
        "--out-dir",
        str(run_dir),
    ]
    cmd.extend(child_args)
    if seed is not None and not has_option(child_args, "--seed"):
        cmd.extend(["--seed", str(int(seed))])
    return cmd


def run_child(
    *,
    method: str,
    script_path: Path,
    image_index: int,
    image_path: Path,
    watermark_path: Path,
    method_root: Path,
    python_exe: str,
    child_args: Sequence[str],
    seed: Optional[int],
    timeout: int,
    dry_run: bool,
) -> Dict[str, Any]:
    run_dir = method_root / f"{image_index:03d}_{image_path.stem}"
    run_dir.mkdir(parents=True, exist_ok=True)
    cmd = build_child_cmd(
        python_exe=python_exe,
        script_path=script_path,
        image_path=image_path,
        watermark_path=watermark_path,
        run_dir=run_dir,
        child_args=child_args,
        seed=seed,
    )

    # Save exact command for reproducibility.
    write_json(run_dir / "batch_command.json", {"cmd": cmd, "seed": seed, "method": method})

    if dry_run:
        return failed_row(
            image_index=image_index,
            image_path=image_path,
            method=method,
            returncode=None,
            run_dir=run_dir,
            stdout_log=None,
            stderr_log=None,
            error="dry_run: command was not executed",
        )

    try:
        completed = subprocess.run(
            cmd,
            text=True,
            capture_output=True,
            cwd=str(script_path.resolve().parent),
            timeout=None if timeout <= 0 else timeout,
        )
    except subprocess.TimeoutExpired as exc:
        stdout_path = run_dir / "batch_stdout.txt"
        stderr_path = run_dir / "batch_stderr.txt"
        stdout_text = exc.stdout if isinstance(exc.stdout, str) else ""
        stderr_text = exc.stderr if isinstance(exc.stderr, str) else ""
        stdout_path.write_text(stdout_text, encoding="utf-8", errors="replace")
        stderr_path.write_text(stderr_text, encoding="utf-8", errors="replace")
        return failed_row(
            image_index=image_index,
            image_path=image_path,
            method=method,
            returncode=None,
            run_dir=run_dir,
            stdout_log=stdout_path,
            stderr_log=stderr_path,
            error=f"timeout after {timeout} seconds",
        )

    stdout_log, stderr_log = save_console_logs(run_dir, completed)

    if completed.returncode != 0:
        return failed_row(
            image_index=image_index,
            image_path=image_path,
            method=method,
            returncode=completed.returncode,
            run_dir=run_dir,
            stdout_log=stdout_log,
            stderr_log=stderr_log,
            error=f"child script failed with returncode={completed.returncode}",
        )

    final_report_path = run_dir / "final_report.json"
    if not final_report_path.exists():
        return failed_row(
            image_index=image_index,
            image_path=image_path,
            method=method,
            returncode=completed.returncode,
            run_dir=run_dir,
            stdout_log=stdout_log,
            stderr_log=stderr_log,
            error="final_report.json was not created",
        )

    try:
        return row_from_final_report(
            image_index=image_index,
            image_path=image_path,
            method=method,
            returncode=completed.returncode,
            run_dir=run_dir,
            final_report_path=final_report_path,
            stdout_log=stdout_log,
            stderr_log=stderr_log,
        )
    except Exception as exc:
        return failed_row(
            image_index=image_index,
            image_path=image_path,
            method=method,
            returncode=completed.returncode,
            run_dir=run_dir,
            stdout_log=stdout_log,
            stderr_log=stderr_log,
            error=f"cannot parse final_report.json: {exc!r}",
        )


def mean(values: List[float]) -> Optional[float]:
    clean = [v for v in values if v is not None and not math.isnan(v) and not math.isinf(v)]
    if not clean:
        return None
    return sum(clean) / len(clean)


def build_mean_by_method(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for method in sorted({str(r.get("method", "")) for r in rows if r.get("method")}):
        method_rows = [r for r in rows if r.get("method") == method and r.get("status") == "ok"]
        failed_rows = [r for r in rows if r.get("method") == method and r.get("status") != "ok"]
        row: Dict[str, Any] = {
            "method": method,
            "n_ok": len(method_rows),
            "n_failed": len(failed_rows),
        }
        for col in NUMERIC_MEAN_COLUMNS:
            vals = [to_float(r.get(col)) for r in method_rows]
            row[f"mean_{col}"] = mean([v for v in vals if v is not None])
        out.append(row)
    return out


def build_failures(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [r for r in rows if r.get("status") != "ok"]


def build_wide_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[Tuple[int, str], Dict[str, Any]] = {}
    for r in rows:
        key = (int(r.get("image_index", 0)), str(r.get("image_file", "")))
        base = grouped.setdefault(key, {
            "image_index": r.get("image_index"),
            "image_file": r.get("image_file"),
            "image_stem": r.get("image_stem"),
            "theta": r.get("theta"),
            "sx": r.get("sx"),
            "sy": r.get("sy"),
            "tx": r.get("tx"),
            "ty": r.get("ty"),
            "with_shift": r.get("with_shift"),
        })
        prefix = str(r.get("method", "")).lower()
        for col in [
            "status",
            "BER_after_alignment",
            "NC_after_alignment",
            "bit_accuracy_after_alignment",
            "good_matches",
            "inliers",
            "inlier_ratio",
            "reprojection_rmse_inliers_px",
            "reprojection_mean_inliers_px",
            "aligned_image",
            "inliers_report_image",
            "error",
        ]:
            base[f"{prefix}_{col}"] = r.get(col)
    return [grouped[k] for k in sorted(grouped.keys())]


def maybe_write_xlsx(path: Path, tables: Dict[str, Tuple[List[Dict[str, Any]], Sequence[str]]]) -> bool:
    try:
        from openpyxl import Workbook  # type: ignore
    except Exception:
        return False

    wb = Workbook()
    default_ws = wb.active
    wb.remove(default_ws)

    for sheet_name, (rows, columns) in tables.items():
        ws = wb.create_sheet(title=sheet_name[:31])
        cols = list(columns)
        ws.append(cols)
        for r in rows:
            ws.append([r.get(c, "") for c in cols])
        ws.freeze_panes = "A2"
        for col_idx, col_name in enumerate(cols, start=1):
            max_len = min(max(len(str(col_name)), 12), 55)
            ws.column_dimensions[chr(64 + col_idx) if col_idx <= 26 else ws.cell(1, col_idx).column_letter].width = max_len

    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return True


def parse_args() -> Tuple[argparse.Namespace, List[str]]:
    p = argparse.ArgumentParser(
        description="Run SIFT and ORB pipelines for a directory of images and aggregate metrics.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--images-dir", required=True, help="Directory with cover images.")
    p.add_argument("--watermark", required=True, help="Watermark image path.")
    p.add_argument("--out-dir", default="", help="Output batch directory.")
    p.add_argument("--limit", type=int, default=30, help="Maximum number of images to process. Use 0 for all images.")
    p.add_argument("--recursive", action="store_true", help="Search images recursively.")
    p.add_argument("--sift-script", default="sift_watermark_full_pipeline_with_report_matches.py")
    p.add_argument("--orb-script", default="orb_watermark_full_pipeline_with_report_matches.py")
    p.add_argument("--python", default=sys.executable, help="Python executable for child scripts.")
    p.add_argument("--seed-base", type=int, default=20260512, help="Seed for first image; next images use seed-base + index.")
    p.add_argument("--no-auto-seed", action="store_true", help="Do not automatically pass --seed to child scripts.")
    p.add_argument("--timeout", type=int, default=0, help="Timeout per child run in seconds. 0 means no timeout.")
    p.add_argument("--delimiter", default=";", help="CSV delimiter.")
    p.add_argument("--dry-run", action="store_true", help="Only write commands, do not execute child scripts.")
    p.add_argument("--stop-on-error", action="store_true", help="Stop batch after first failed child run.")
    p.add_argument("--only", choices=["both", "sift", "orb"], default="both", help="Which method(s) to run.")

    args, child_args = p.parse_known_args()
    if child_args and child_args[0] == "--":
        child_args = child_args[1:]
    validate_child_args(child_args)
    return args, child_args


def main() -> None:
    args, child_args = parse_args()

    images_dir = Path(args.images_dir).resolve()
    watermark_path = ensure_file(Path(args.watermark), "watermark")

    script_base = Path.cwd()
    sift_script = ensure_file((script_base / args.sift_script) if not Path(args.sift_script).is_absolute() else Path(args.sift_script), "sift-script")
    orb_script = ensure_file((script_base / args.orb_script) if not Path(args.orb_script).is_absolute() else Path(args.orb_script), "orb-script")

    if args.out_dir:
        out_root = Path(args.out_dir).resolve()
    else:
        out_root = (Path("outputs") / f"batch_sift_orb_{now_stamp()}").resolve()

    runs_root = out_root / "runs"
    reports_root = out_root / "reports"
    runs_root.mkdir(parents=True, exist_ok=True)
    reports_root.mkdir(parents=True, exist_ok=True)

    images = collect_images(images_dir, limit=int(args.limit), recursive=bool(args.recursive))
    if not images:
        raise RuntimeError(f"No images found in {images_dir}")

    methods: List[Tuple[str, Path]] = []
    if args.only in ("both", "sift"):
        methods.append(("sift", sift_script))
    if args.only in ("both", "orb"):
        methods.append(("orb", orb_script))

    config = {
        "images_dir": str(images_dir),
        "watermark": str(watermark_path),
        "out_dir": str(out_root),
        "limit": int(args.limit),
        "recursive": bool(args.recursive),
        "sift_script": str(sift_script),
        "orb_script": str(orb_script),
        "python": args.python,
        "seed_base": int(args.seed_base),
        "auto_seed": not bool(args.no_auto_seed),
        "timeout": int(args.timeout),
        "only": args.only,
        "child_args": list(child_args),
        "images": [str(p) for p in images],
    }
    write_json(reports_root / "00_batch_config.json", config)

    print(f"Images found: {len(images)}")
    print(f"Output dir  : {out_root}")
    print(f"Child args  : {' '.join(child_args) if child_args else '(none)'}")

    detail_rows: List[Dict[str, Any]] = []
    total_runs = len(images) * len(methods)
    run_no = 0

    for idx, img_path in enumerate(images, start=1):
        seed = None if args.no_auto_seed else int(args.seed_base) + idx - 1
        for method, script_path in methods:
            run_no += 1
            print(f"[{run_no}/{total_runs}] {method.upper()} | {idx:03d}/{len(images):03d} | {img_path.name}")
            method_root = runs_root / method
            row = run_child(
                method=method,
                script_path=script_path,
                image_index=idx,
                image_path=img_path,
                watermark_path=watermark_path,
                method_root=method_root,
                python_exe=str(args.python),
                child_args=child_args,
                seed=seed,
                timeout=int(args.timeout),
                dry_run=bool(args.dry_run),
            )
            detail_rows.append(row)
            if row.get("status") != "ok":
                print(f"  FAILED: {row.get('error')}")
                if args.stop_on_error:
                    print("Stopping because --stop-on-error is enabled.")
                    break
            else:
                print(
                    "  OK: BER={ber}, NC={nc}, inliers={inl}, ratio={ratio}, reproj_rmse={rmse}".format(
                        ber=row.get("BER_after_alignment"),
                        nc=row.get("NC_after_alignment"),
                        inl=row.get("inliers"),
                        ratio=row.get("inlier_ratio"),
                        rmse=row.get("reprojection_rmse_inliers_px"),
                    )
                )
        if args.stop_on_error and any(r.get("status") != "ok" for r in detail_rows[-len(methods):]):
            break

    mean_rows = build_mean_by_method(detail_rows)
    failure_rows = build_failures(detail_rows)
    wide_rows = build_wide_rows(detail_rows)

    detail_csv = reports_root / "01_detailed_results.csv"
    mean_csv = reports_root / "02_mean_by_method.csv"
    wide_csv = reports_root / "03_wide_results.csv"
    failures_csv = reports_root / "04_failures.csv"

    write_csv(detail_csv, detail_rows, DETAIL_COLUMNS, delimiter=args.delimiter)
    mean_columns = ["method", "n_ok", "n_failed"] + [f"mean_{c}" for c in NUMERIC_MEAN_COLUMNS]
    write_csv(mean_csv, mean_rows, mean_columns, delimiter=args.delimiter)

    wide_columns = sorted({k for r in wide_rows for k in r.keys()})
    preferred_wide_start = ["image_index", "image_file", "image_stem", "theta", "sx", "sy", "tx", "ty", "with_shift"]
    wide_columns = preferred_wide_start + [c for c in wide_columns if c not in preferred_wide_start]
    write_csv(wide_csv, wide_rows, wide_columns, delimiter=args.delimiter)
    write_csv(failures_csv, failure_rows, DETAIL_COLUMNS, delimiter=args.delimiter)

    xlsx_path = reports_root / "batch_summary.xlsx"
    xlsx_written = maybe_write_xlsx(
        xlsx_path,
        {
            "detailed_results": (detail_rows, DETAIL_COLUMNS),
            "mean_by_method": (mean_rows, mean_columns),
            "wide_results": (wide_rows, wide_columns),
            "failures": (failure_rows, DETAIL_COLUMNS),
        },
    )

    batch_summary = {
        "out_dir": str(out_root),
        "n_images_requested": int(args.limit),
        "n_images_processed": len(images),
        "n_runs": len(detail_rows),
        "n_ok": sum(1 for r in detail_rows if r.get("status") == "ok"),
        "n_failed": sum(1 for r in detail_rows if r.get("status") != "ok"),
        "tables": {
            "detailed_results_csv": str(detail_csv),
            "mean_by_method_csv": str(mean_csv),
            "wide_results_csv": str(wide_csv),
            "failures_csv": str(failures_csv),
            "xlsx": str(xlsx_path) if xlsx_written else None,
        },
        "mean_by_method": mean_rows,
        "failures": failure_rows,
    }
    write_json(out_root / "batch_final_report.json", batch_summary)

    print("\nГотово.")
    print("Папка batch-результата:", out_root)
    print("Итоговая таблица       :", detail_csv)
    print("Средние по методам     :", mean_csv)
    print("Широкая таблица        :", wide_csv)
    print("Ошибки запусков        :", failures_csv)
    if xlsx_written:
        print("Excel-файл             :", xlsx_path)
    else:
        print("Excel-файл             : не создан (openpyxl не установлен). CSV-файлы сохранены.")


if __name__ == "__main__":
    main()
