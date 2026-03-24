#!/usr/bin/env python3
from __future__ import annotations

"""
Baseline evaluation under geometric attacks, without synchronization recovery.

This script is designed to work with the current watermarking baseline located in
main.py (the user's current integrated embedding/extraction implementation).

Outputs:
- single-attack mode: attacked image, extracted watermark, JSON metadata
- random-batch mode: CSV report + optional attacked image dumps for first K samples
"""

import argparse
import csv
import json
import math
import random
from pathlib import Path
from typing import Dict, List

import numpy as np

import main as wm
from attacks import AttackParams, apply_geometric_attack, sample_attack_params


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64)
    bf = b.astype(np.float64)
    mse = float(np.mean((af - bf) ** 2))
    if mse == 0.0:
        return float("inf")
    return 10.0 * math.log10((255.0 ** 2) / mse)


def watermark_metrics(ref_bits: np.ndarray, ext_bits: np.ndarray) -> Dict[str, float]:
    return {
        "accuracy": wm.bit_accuracy(ref_bits, ext_bits),
        "ber": wm.ber(ref_bits, ext_bits),
        "nc": wm.nc(ref_bits, ext_bits),
    }


def build_stego_and_context(args) -> Dict[str, object]:
    cover_rgb = wm.load_rgb_image(args.cover)
    wm_bits = wm.preprocess_watermark(args.watermark, size=(32, 32), threshold=args.threshold)
    chaos_key = wm.ChaosKey(x0=args.x0, y0=args.y0, z0=args.z0, a=args.a, b=args.b, c=args.c)

    embed_result = wm.embed_watermark(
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
    return {
        "cover_rgb": cover_rgb,
        "wm_bits": wm_bits,
        "embed_result": embed_result,
    }


def evaluate_single_attack(ctx: Dict[str, object], params: AttackParams, args, outdir: Path) -> Dict[str, float]:
    cover_rgb = ctx["cover_rgb"]
    wm_bits = ctx["wm_bits"]
    embed_result = ctx["embed_result"]

    stego_rgb = embed_result.stego_rgb_u8
    attack = apply_geometric_attack(
        stego_rgb,
        theta=params.theta,
        scale=params.scale,
        tx=params.tx,
        ty=params.ty,
        interpolation=args.interpolation,
        fill=args.fill,
    )

    ext_bits, ext_encoded = wm.extract_watermark(
        attack.image,
        chaos_pack=embed_result.chaotic_pack,
        delta=args.delta,
        wm_shape=(32, 32),
        u_mode=args.u_mode,
    )

    wm_metrics = watermark_metrics(wm_bits, ext_bits)
    attack_psnr = psnr(stego_rgb, attack.image)

    attacked_path = outdir / "attacked.png"
    extracted_path = outdir / "extracted_from_attacked.png"
    extracted_encoded_path = outdir / "encoded_bits_from_attacked.png"
    meta_path = outdir / "attack_metadata.json"

    wm.save_rgb_image(attacked_path, attack.image)
    wm.save_gray_image(extracted_path, ext_bits * 255)
    wm.save_gray_image(extracted_encoded_path, ext_encoded * 255)
    attack.save_metadata(str(meta_path))

    result = {
        "theta": params.theta,
        "scale": params.scale,
        "tx": params.tx,
        "ty": params.ty,
        "accuracy": wm_metrics["accuracy"],
        "ber": wm_metrics["ber"],
        "nc": wm_metrics["nc"],
        "attack_psnr": attack_psnr,
    }

    report = {
        "attack": params.as_dict(),
        "watermark_metrics": wm_metrics,
        "attack_psnr_vs_stego": attack_psnr,
        "paths": {
            "attacked": str(attacked_path),
            "extracted": str(extracted_path),
            "extracted_encoded": str(extracted_encoded_path),
            "metadata": str(meta_path),
        },
    }
    with open(outdir / "single_attack_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    return result


def evaluate_random_batch(ctx: Dict[str, object], args, outdir: Path) -> List[Dict[str, float]]:
    embed_result = ctx["embed_result"]
    wm_bits = ctx["wm_bits"]
    stego_rgb = embed_result.stego_rgb_u8

    rng = random.Random(args.seed)
    rows: List[Dict[str, float]] = []
    dump_limit = max(0, args.dump_first)

    for idx in range(args.num_samples):
        params = sample_attack_params(
            rotation_range=(args.rot_min, args.rot_max),
            scale_range=(args.scale_min, args.scale_max),
            tx_range=(args.tx_min, args.tx_max),
            ty_range=(args.ty_min, args.ty_max),
            rng=rng,
        )
        attack = apply_geometric_attack(
            stego_rgb,
            theta=params.theta,
            scale=params.scale,
            tx=params.tx,
            ty=params.ty,
            interpolation=args.interpolation,
            fill=args.fill,
        )
        ext_bits, _ = wm.extract_watermark(
            attack.image,
            chaos_pack=embed_result.chaotic_pack,
            delta=args.delta,
            wm_shape=(32, 32),
            u_mode=args.u_mode,
        )
        wm_metrics = watermark_metrics(wm_bits, ext_bits)
        row = {
            "sample_id": idx,
            "theta": params.theta,
            "scale": params.scale,
            "tx": params.tx,
            "ty": params.ty,
            "accuracy": wm_metrics["accuracy"],
            "ber": wm_metrics["ber"],
            "nc": wm_metrics["nc"],
            "attack_psnr": psnr(stego_rgb, attack.image),
        }
        rows.append(row)

        if idx < dump_limit:
            sample_dir = outdir / f"sample_{idx:04d}"
            sample_dir.mkdir(parents=True, exist_ok=True)
            wm.save_rgb_image(sample_dir / "attacked.png", attack.image)
            wm.save_gray_image(sample_dir / "extracted.png", ext_bits * 255)
            attack.save_metadata(str(sample_dir / "attack_metadata.json"))

    return rows


def save_batch_csv(rows: List[Dict[str, float]], path: Path) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize_rows(rows: List[Dict[str, float]]) -> Dict[str, float]:
    if not rows:
        return {}
    keys = ["accuracy", "ber", "nc", "attack_psnr"]
    summary = {f"mean_{k}": float(np.mean([r[k] for r in rows])) for k in keys}
    summary.update({f"min_{k}": float(np.min([r[k] for r in rows])) for k in keys})
    summary.update({f"max_{k}": float(np.max([r[k] for r in rows])) for k in keys})
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Baseline geometric-attack evaluation without sync recovery")
    parser.add_argument("--cover", type=str, default="data/lena.png")
    parser.add_argument("--watermark", type=str, default="data/hse.png")
    parser.add_argument("--outdir", type=str, default="outputs/baseline_attacks")

    # embedding params: kept aligned with the current watermark baseline
    parser.add_argument("--delta", type=float, default=120.0)
    parser.add_argument("--threshold", type=int, default=128)
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--chaos-discard", type=int, default=500)
    parser.add_argument("--x0", type=float, default=1.0)
    parser.add_argument("--y0", type=float, default=1.0)
    parser.add_argument("--z0", type=float, default=1.0)
    parser.add_argument("--a", type=float, default=15.0)
    parser.add_argument("--b", type=float, default=15.0)
    parser.add_argument("--c", type=float, default=15.0)
    parser.add_argument("--u-mode", type=str, default="mean", choices=["mean", "s1"])
    parser.add_argument("--max-cell-jumps", type=int, default=2)
    parser.add_argument("--no-sort-singular-values", action="store_true")

    # attack params
    parser.add_argument("--interpolation", type=str, default="bilinear", choices=["nearest", "bilinear", "bicubic"])
    parser.add_argument("--fill", type=int, default=0, help="fill color for outside-canvas pixels")

    parser.add_argument("--mode", type=str, default="single", choices=["single", "random-batch"])
    parser.add_argument("--theta", type=float, default=0.0)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--tx", type=float, default=0.0)
    parser.add_argument("--ty", type=float, default=0.0)

    parser.add_argument("--num-samples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rot-min", type=float, default=-8.0)
    parser.add_argument("--rot-max", type=float, default=8.0)
    parser.add_argument("--scale-min", type=float, default=0.97)
    parser.add_argument("--scale-max", type=float, default=1.03)
    parser.add_argument("--tx-min", type=float, default=-8.0)
    parser.add_argument("--tx-max", type=float, default=8.0)
    parser.add_argument("--ty-min", type=float, default=-8.0)
    parser.add_argument("--ty-max", type=float, default=8.0)
    parser.add_argument("--dump-first", type=int, default=0, help="save attacked images for the first K random samples")

    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    ctx = build_stego_and_context(args)

    # save reference artifacts once
    wm.save_rgb_image(outdir / "stego_reference.png", ctx["embed_result"].stego_rgb_u8)
    wm.save_gray_image(outdir / "watermark_reference.png", ctx["wm_bits"] * 255)
    wm.save_gray_image(outdir / "watermark_embedded_bits.png", ctx["embed_result"].embedded_bits * 255)
    wm.save_gray_image(outdir / "xor_mask.png", ctx["embed_result"].chaotic_pack.materials["xor_mask"] * 255)

    if args.mode == "single":
        params = AttackParams(theta=args.theta, scale=args.scale, tx=args.tx, ty=args.ty)
        row = evaluate_single_attack(ctx, params, args, outdir)
        print("Mode: single")
        print(f"Attack: theta={row['theta']:.4f}, scale={row['scale']:.6f}, tx={row['tx']:.4f}, ty={row['ty']:.4f}")
        print(f"Accuracy: {row['accuracy']:.6f}")
        print(f"BER:      {row['ber']:.6f}")
        print(f"NC:       {row['nc']:.6f}")
        print(f"PSNR(attacked vs stego): {row['attack_psnr']:.4f} dB")
        return

    rows = evaluate_random_batch(ctx, args, outdir)
    csv_path = outdir / "random_batch_report.csv"
    save_batch_csv(rows, csv_path)
    summary = summarize_rows(rows)
    with open(outdir / "random_batch_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("Mode: random-batch")
    print(f"Samples: {len(rows)}")
    print(f"CSV:     {csv_path}")
    if summary:
        print(f"Mean Accuracy: {summary['mean_accuracy']:.6f}")
        print(f"Mean BER:      {summary['mean_ber']:.6f}")
        print(f"Mean NC:       {summary['mean_nc']:.6f}")
        print(f"Mean PSNR(attacked vs stego): {summary['mean_attack_psnr']:.4f} dB")


if __name__ == "__main__":
    main()
