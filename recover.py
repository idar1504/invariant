#!/usr/bin/env python3
from __future__ import annotations

"""
Synchronization recovery inference script.

What it does:
1. loads a trained MLP bundle from train_mlp.py
2. extracts Cauchy/QDCT-like features from an attacked image
3. predicts geometric attack parameters (theta, scale, tx, ty)
4. applies inverse geometric correction
5. runs the current watermark extractor on:
   - attacked image without recovery
   - recovered image with predicted parameters
   - optional oracle recovery if true parameters are available
6. saves images, extracted watermarks and a JSON report

Designed to work with the current project files in the same folder:
- main.py
- attacks.py
- features.py
- chaos.py
"""

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np

import main as wm
from attacks import invert_geometric_attack
from features import extract_cauchy_feature_vector, get_feature_names


TARGET_NAMES = ["theta", "scale", "tx", "ty"]


# -----------------------------
# Small IO / metrics helpers
# -----------------------------


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)



def save_json(path: Path, obj: Dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)



def load_json_if_exists(path: Optional[Path]) -> Optional[Dict]:
    if path is None or not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)



def psnr(a: np.ndarray, b: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float64)
    bf = np.asarray(b, dtype=np.float64)
    mse = float(np.mean((af - bf) ** 2))
    if mse == 0.0:
        return float("inf")
    return 10.0 * math.log10((255.0 ** 2) / mse)



def watermark_metrics(ref_bits: np.ndarray, ext_bits: np.ndarray) -> Dict[str, float]:
    return {
        "accuracy": float(wm.bit_accuracy(ref_bits, ext_bits)),
        "ber": float(wm.ber(ref_bits, ext_bits)),
        "nc": float(wm.nc(ref_bits, ext_bits)),
    }


# -----------------------------
# Model loading / prediction
# -----------------------------


def load_recovery_bundle(model_path: Path) -> Dict:
    if not model_path.exists():
        raise FileNotFoundError(f"Model bundle not found: {model_path}")
    bundle = joblib.load(model_path)
    if not isinstance(bundle, dict):
        raise TypeError("Model file must be a bundle dict created by train_mlp.py")
    for key in ["model", "x_scaler", "y_scaler"]:
        if key not in bundle:
            raise KeyError(f"Model bundle missing key: {key}")
    return bundle



def predict_attack_params_from_features(features_vec: np.ndarray, bundle: Dict) -> Dict[str, float]:
    x_scaler = bundle["x_scaler"]
    y_scaler = bundle["y_scaler"]
    model = bundle["model"]

    x = np.asarray(features_vec, dtype=np.float64).reshape(1, -1)
    xs = x_scaler.transform(x)
    yp_s = model.predict(xs)
    yp = y_scaler.inverse_transform(np.asarray(yp_s, dtype=np.float64).reshape(1, -1))[0]
    return {name: float(val) for name, val in zip(TARGET_NAMES, yp.tolist())}



def predict_attack_params(image_rgb: np.ndarray, bundle: Dict) -> Tuple[np.ndarray, Dict[str, float]]:
    feat = np.asarray(extract_cauchy_feature_vector(image_rgb), dtype=np.float64).ravel()
    pred = predict_attack_params_from_features(feat, bundle)
    return feat, pred


# -----------------------------
# Chaos / extraction context
# -----------------------------


def build_chaos_pack_from_args(args, wm_shape: Tuple[int, int]):
    if not hasattr(wm, "prepare_chaos_pack"):
        raise AttributeError(
            "main.py does not expose prepare_chaos_pack(...). "
            "Use the current integrated watermark baseline that already supports S1/S2/S3."
        )
    chaos_key = wm.ChaosKey(x0=args.x0, y0=args.y0, z0=args.z0, a=args.a, b=args.b, c=args.c)
    num_blocks = (args.roi_size // args.block_size) * (args.roi_size // args.block_size)
    return wm.prepare_chaos_pack(
        wm_shape=wm_shape,
        num_blocks=num_blocks,
        key=chaos_key,
        discard=args.chaos_discard,
    )



def extract_watermark_with_context(
    image_rgb: np.ndarray,
    chaos_pack,
    args,
    wm_shape: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    restored_bits, encoded_bits = wm.extract_watermark(
        image_rgb,
        chaos_pack=chaos_pack,
        delta=args.delta,
        roi_size=args.roi_size,
        block_size=args.block_size,
        wm_shape=wm_shape,
        u_mode=args.u_mode,
    )
    return restored_bits, encoded_bits


# -----------------------------
# Metadata / oracle params
# -----------------------------


def resolve_true_params(args) -> Optional[Dict[str, float]]:
    if args.metadata:
        meta = load_json_if_exists(Path(args.metadata))
        if meta is not None and all(k in meta for k in TARGET_NAMES):
            return {k: float(meta[k]) for k in TARGET_NAMES}

    inline = {
        "theta": args.oracle_theta,
        "scale": args.oracle_scale,
        "tx": args.oracle_tx,
        "ty": args.oracle_ty,
    }
    if all(v is not None for v in inline.values()):
        return {k: float(v) for k, v in inline.items()}

    return None


# -----------------------------
# Main recovery pipeline
# -----------------------------


def run_recovery(args) -> None:
    outdir = Path(args.outdir)
    ensure_dir(outdir)

    bundle = load_recovery_bundle(Path(args.model))

    attacked_path = Path(args.attacked)
    attacked_rgb = wm.load_rgb_image(attacked_path)

    wm_bits = wm.preprocess_watermark(args.watermark, size=(32, 32), threshold=args.threshold)
    wm_shape = tuple(int(v) for v in wm_bits.shape)
    chaos_pack = build_chaos_pack_from_args(args, wm_shape=wm_shape)

    feature_vec, pred_params = predict_attack_params(attacked_rgb, bundle)
    pred_recovery = invert_geometric_attack(
        attacked_rgb,
        theta=pred_params["theta"],
        scale=pred_params["scale"],
        tx=pred_params["tx"],
        ty=pred_params["ty"],
        interpolation=args.interpolation,
        fill=args.fill,
    )

    # Extract in three regimes when possible
    no_rec_bits, no_rec_encoded = extract_watermark_with_context(attacked_rgb, chaos_pack, args, wm_shape)
    pred_bits, pred_encoded = extract_watermark_with_context(pred_recovery.image, chaos_pack, args, wm_shape)

    true_params = resolve_true_params(args)
    oracle_recovery = None
    oracle_bits = None
    oracle_encoded = None
    if true_params is not None:
        oracle_recovery = invert_geometric_attack(
            attacked_rgb,
            theta=true_params["theta"],
            scale=true_params["scale"],
            tx=true_params["tx"],
            ty=true_params["ty"],
            interpolation=args.interpolation,
            fill=args.fill,
        )
        oracle_bits, oracle_encoded = extract_watermark_with_context(oracle_recovery.image, chaos_pack, args, wm_shape)

    # Save artifacts
    attacked_input_path = outdir / "attacked_input.png"
    predicted_recovered_path = outdir / "recovered_predicted.png"
    no_recovery_wm_path = outdir / "extracted_no_recovery.png"
    recovered_wm_path = outdir / "extracted_recovered.png"
    no_recovery_encoded_path = outdir / "extracted_no_recovery_encoded.png"
    recovered_encoded_path = outdir / "extracted_recovered_encoded.png"
    wm_ref_path = outdir / "watermark_reference.png"
    features_json_path = outdir / "predicted_features.json"
    report_json_path = outdir / "recovery_report.json"

    wm.save_rgb_image(attacked_input_path, attacked_rgb)
    wm.save_rgb_image(predicted_recovered_path, pred_recovery.image)
    wm.save_gray_image(no_recovery_wm_path, no_rec_bits * 255)
    wm.save_gray_image(recovered_wm_path, pred_bits * 255)
    wm.save_gray_image(no_recovery_encoded_path, no_rec_encoded * 255)
    wm.save_gray_image(recovered_encoded_path, pred_encoded * 255)
    wm.save_gray_image(wm_ref_path, wm_bits * 255)

    oracle_paths = {}
    if oracle_recovery is not None and oracle_bits is not None and oracle_encoded is not None:
        oracle_img_path = outdir / "recovered_oracle.png"
        oracle_wm_path = outdir / "extracted_oracle.png"
        oracle_encoded_path = outdir / "extracted_oracle_encoded.png"
        wm.save_rgb_image(oracle_img_path, oracle_recovery.image)
        wm.save_gray_image(oracle_wm_path, oracle_bits * 255)
        wm.save_gray_image(oracle_encoded_path, oracle_encoded * 255)
        oracle_paths = {
            "recovered_oracle": str(oracle_img_path),
            "extracted_oracle": str(oracle_wm_path),
            "extracted_oracle_encoded": str(oracle_encoded_path),
        }

    feat_names = get_feature_names() if hasattr(get_feature_names, "__call__") else [f"f{i}" for i in range(len(feature_vec))]
    save_json(features_json_path, {
        "feature_names": feat_names,
        "features": {name: float(val) for name, val in zip(feat_names, feature_vec.tolist())},
    })

    # Metrics / report
    no_recovery_metrics = watermark_metrics(wm_bits, no_rec_bits)
    predicted_recovery_metrics = watermark_metrics(wm_bits, pred_bits)

    report: Dict[str, object] = {
        "input": {
            "attacked": str(attacked_path),
            "watermark": str(args.watermark),
            "model": str(args.model),
            "metadata": str(args.metadata) if args.metadata else None,
        },
        "prediction": {
            "params": pred_params,
            "feature_dim": int(feature_vec.size),
            "feature_file": str(features_json_path),
        },
        "watermark_metrics": {
            "no_recovery": no_recovery_metrics,
            "predicted_recovery": predicted_recovery_metrics,
        },
        "paths": {
            "attacked_input": str(attacked_input_path),
            "recovered_predicted": str(predicted_recovered_path),
            "extracted_no_recovery": str(no_recovery_wm_path),
            "extracted_recovered": str(recovered_wm_path),
            "extracted_no_recovery_encoded": str(no_recovery_encoded_path),
            "extracted_recovered_encoded": str(recovered_encoded_path),
            "watermark_reference": str(wm_ref_path),
            **oracle_paths,
        },
    }

    if true_params is not None:
        param_errors = {k: float(pred_params[k] - true_params[k]) for k in TARGET_NAMES}
        report["oracle"] = {
            "true_params": true_params,
            "pred_minus_true": param_errors,
        }
        if oracle_bits is not None:
            report["watermark_metrics"]["oracle_recovery"] = watermark_metrics(wm_bits, oracle_bits)

    # Optional image quality info against attacked image itself.
    report["image_metrics"] = {
        "psnr_attacked_vs_predicted_recovered": psnr(attacked_rgb, pred_recovery.image),
    }
    if oracle_recovery is not None:
        report["image_metrics"]["psnr_attacked_vs_oracle_recovered"] = psnr(attacked_rgb, oracle_recovery.image)

    save_json(report_json_path, report)

    # Console summary
    print(f"Attacked image:       {attacked_path}")
    print(f"Model:               {args.model}")
    print(f"Output dir:          {outdir}")
    print(f"Saved attacked:      {attacked_input_path.name}")
    print(f"Saved predicted rec: {predicted_recovered_path.name}")
    print(f"Predicted theta:     {pred_params['theta']:.6f}")
    print(f"Predicted scale:     {pred_params['scale']:.6f}")
    print(f"Predicted tx:        {pred_params['tx']:.6f}")
    print(f"Predicted ty:        {pred_params['ty']:.6f}")
    print("")
    print("Watermark metrics:")
    print(
        f"No recovery       -> Accuracy: {no_recovery_metrics['accuracy']:.6f}, "
        f"BER: {no_recovery_metrics['ber']:.6f}, NC: {no_recovery_metrics['nc']:.6f}"
    )
    print(
        f"Predicted recovery-> Accuracy: {predicted_recovery_metrics['accuracy']:.6f}, "
        f"BER: {predicted_recovery_metrics['ber']:.6f}, NC: {predicted_recovery_metrics['nc']:.6f}"
    )
    if true_params is not None and oracle_bits is not None:
        oracle_metrics = report["watermark_metrics"]["oracle_recovery"]
        print(
            f"Oracle recovery   -> Accuracy: {oracle_metrics['accuracy']:.6f}, "
            f"BER: {oracle_metrics['ber']:.6f}, NC: {oracle_metrics['nc']:.6f}"
        )
        print("")
        print("Parameter errors (pred - true):")
        for name in TARGET_NAMES:
            print(f"{name:>6}: {report['oracle']['pred_minus_true'][name]:.6f}")


# -----------------------------
# CLI
# -----------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Recover synchronization using a trained MLP model")

    parser.add_argument("--attacked", type=str, required=True, help="Path to attacked stego image")
    parser.add_argument("--watermark", type=str, required=True, help="Path to original watermark image (for reference metrics)")
    parser.add_argument("--model", type=str, default="models/sync_recovery/mlp_sync_recovery.joblib")
    parser.add_argument("--outdir", type=str, default="outputs/recovery")
    parser.add_argument("--metadata", type=str, default="", help="Optional metadata.json with true theta/scale/tx/ty")

    # extraction / embedding context must stay aligned with the trained pipeline
    parser.add_argument("--delta", type=float, default=120.0)
    parser.add_argument("--threshold", type=int, default=128)
    parser.add_argument("--chaos-discard", type=int, default=500)
    parser.add_argument("--x0", type=float, default=1.0)
    parser.add_argument("--y0", type=float, default=1.0)
    parser.add_argument("--z0", type=float, default=1.0)
    parser.add_argument("--a", type=float, default=15.0)
    parser.add_argument("--b", type=float, default=15.0)
    parser.add_argument("--c", type=float, default=15.0)
    parser.add_argument("--u-mode", type=str, default="mean", choices=["mean", "s1"])
    parser.add_argument("--roi-size", type=int, default=256)
    parser.add_argument("--block-size", type=int, default=8)

    # inverse transform settings
    parser.add_argument("--interpolation", type=str, default="bilinear", choices=["nearest", "bilinear", "bicubic"])
    parser.add_argument("--fill", type=int, default=0)

    # optional oracle params if metadata is unavailable
    parser.add_argument("--oracle-theta", type=float, default=None)
    parser.add_argument("--oracle-scale", type=float, default=None)
    parser.add_argument("--oracle-tx", type=float, default=None)
    parser.add_argument("--oracle-ty", type=float, default=None)

    return parser.parse_args()


if __name__ == "__main__":
    run_recovery(parse_args())
