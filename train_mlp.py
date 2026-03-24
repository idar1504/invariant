#!/usr/bin/env python3
from __future__ import annotations

"""
Train MLP regressor for synchronization recovery.

Expected input dataset directory (from dataset_builder.py with --compute-features):
- <dataset_dir>/features.npz         containing X (N, D), y (N, 4)
- <dataset_dir>/feature_records.csv  containing split column aligned with X/y rows
- <dataset_dir>/manifest.json        optional metadata

Outputs:
- <outdir>/mlp_sync_recovery.joblib  full bundle: model + scalers + metadata
- <outdir>/metrics.json
- <outdir>/predictions_test.csv
- <outdir>/train_config.json
"""

import argparse
import csv
import json
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


TARGET_NAMES = ["theta", "scale", "tx", "ty"]


@dataclass(frozen=True)
class TrainConfig:
    dataset_dir: Path
    outdir: Path
    hidden_layers: Tuple[int, ...]
    activation: str
    solver: str
    alpha: float
    batch_size: int
    learning_rate_init: float
    max_iter: int
    random_state: int
    early_stopping: bool
    validation_fraction: float
    n_iter_no_change: int
    tol: float
    train_ratio: float
    val_ratio: float
    test_ratio: float


# -----------------------------
# IO helpers
# -----------------------------


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)



def load_json_if_exists(path: Path) -> Optional[Dict]:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)



def save_json(path: Path, obj: Dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)



def load_csv_rows(path: Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))



def save_predictions_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# -----------------------------
# Dataset loading / splits
# -----------------------------


def parse_hidden_layers(text: str) -> Tuple[int, ...]:
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if not parts:
        raise ValueError("hidden-layers must contain at least one integer, e.g. 256,256,128")
    layers = tuple(int(p) for p in parts)
    if any(v <= 0 for v in layers):
        raise ValueError("hidden layer sizes must be positive integers")
    return layers



def load_features_npz(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(f"Missing features file: {path}")
    data = np.load(path)
    if "X" not in data or "y" not in data:
        raise KeyError(f"{path} must contain arrays 'X' and 'y'")
    X = np.asarray(data["X"], dtype=np.float64)
    y = np.asarray(data["y"], dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"X must be 2D, got shape {X.shape}")
    if y.ndim != 2 or y.shape[1] != 4:
        raise ValueError(f"y must be shape (N, 4), got {y.shape}")
    if X.shape[0] != y.shape[0]:
        raise ValueError(f"X and y row counts differ: {X.shape[0]} vs {y.shape[0]}")
    return X, y



def _normalize_ratios(train_ratio: float, val_ratio: float, test_ratio: float) -> Tuple[float, float, float]:
    s = train_ratio + val_ratio + test_ratio
    if s <= 0:
        raise ValueError("Train/val/test ratios must sum to a positive value")
    return train_ratio / s, val_ratio / s, test_ratio / s



def build_split_indices(
    n: int,
    feature_rows: Optional[Sequence[Dict[str, str]]],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    random_state: int,
) -> Dict[str, np.ndarray]:
    if feature_rows is not None:
        if len(feature_rows) != n:
            raise ValueError(
                f"feature_records.csv row count ({len(feature_rows)}) does not match features.npz rows ({n})"
            )
        splits = [row.get("split", "").strip().lower() for row in feature_rows]
        valid = {"train", "val", "test"}
        if all(s in valid for s in splits):
            idx = np.arange(n)
            out = {
                "train": idx[np.array([s == "train" for s in splits])],
                "val": idx[np.array([s == "val" for s in splits])],
                "test": idx[np.array([s == "test" for s in splits])],
            }
            if len(out["train"]) == 0 or len(out["val"]) == 0 or len(out["test"]) == 0:
                raise ValueError("Split columns found but one of train/val/test is empty")
            return out

    tr, vr, te = _normalize_ratios(train_ratio, val_ratio, test_ratio)
    idx = np.arange(n)
    idx_train, idx_tmp = train_test_split(idx, test_size=(1.0 - tr), random_state=random_state, shuffle=True)
    # idx_tmp contains val+test
    if len(idx_tmp) == 0:
        raise ValueError("Not enough samples for validation/test split")
    test_fraction_within_tmp = te / (vr + te)
    idx_val, idx_test = train_test_split(
        idx_tmp,
        test_size=test_fraction_within_tmp,
        random_state=random_state,
        shuffle=True,
    )
    return {"train": np.sort(idx_train), "val": np.sort(idx_val), "test": np.sort(idx_test)}


# -----------------------------
# Metrics / reporting
# -----------------------------


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))



def summarize_targets(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for i, name in enumerate(TARGET_NAMES):
        yt = y_true[:, i]
        yp = y_pred[:, i]
        out[name] = {
            "mae": float(mean_absolute_error(yt, yp)),
            "rmse": rmse(yt, yp),
            "r2": float(r2_score(yt, yp)),
        }
    out["overall"] = {
        "mae_mean": float(np.mean([out[n]["mae"] for n in TARGET_NAMES])),
        "rmse_mean": float(np.mean([out[n]["rmse"] for n in TARGET_NAMES])),
        "r2_mean": float(np.mean([out[n]["r2"] for n in TARGET_NAMES])),
    }
    return out



def build_prediction_rows(
    idx: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    feature_rows: Optional[Sequence[Dict[str, str]]],
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for pos, original_idx in enumerate(idx.tolist()):
        row: Dict[str, object] = {
            "row_index": int(original_idx),
        }
        if feature_rows is not None:
            meta = feature_rows[original_idx]
            for key in [
                "sample_id",
                "cover_name",
                "cover_stem",
                "split",
                "sample_dir",
                "theta",
                "scale",
                "tx",
                "ty",
            ]:
                if key in meta:
                    row[f"meta_{key}"] = meta[key]

        for j, name in enumerate(TARGET_NAMES):
            row[f"true_{name}"] = float(y_true[pos, j])
            row[f"pred_{name}"] = float(y_pred[pos, j])
            row[f"abs_err_{name}"] = float(abs(y_true[pos, j] - y_pred[pos, j]))
        rows.append(row)
    return rows


# -----------------------------
# Training
# -----------------------------


def fit_model(cfg: TrainConfig) -> None:
    ensure_dir(cfg.outdir)

    X, y = load_features_npz(cfg.dataset_dir / "features.npz")
    manifest = load_json_if_exists(cfg.dataset_dir / "manifest.json")
    feature_rows = None
    feature_records_path = cfg.dataset_dir / "feature_records.csv"
    if feature_records_path.exists():
        feature_rows = load_csv_rows(feature_records_path)

    split_idx = build_split_indices(
        n=X.shape[0],
        feature_rows=feature_rows,
        train_ratio=cfg.train_ratio,
        val_ratio=cfg.val_ratio,
        test_ratio=cfg.test_ratio,
        random_state=cfg.random_state,
    )

    X_train, y_train = X[split_idx["train"]], y[split_idx["train"]]
    X_val, y_val = X[split_idx["val"]], y[split_idx["val"]]
    X_test, y_test = X[split_idx["test"]], y[split_idx["test"]]

    x_scaler = StandardScaler()
    y_scaler = StandardScaler()
    X_train_s = x_scaler.fit_transform(X_train)
    y_train_s = y_scaler.fit_transform(y_train)
    X_val_s = x_scaler.transform(X_val)
    X_test_s = x_scaler.transform(X_test)

    model = MLPRegressor(
        hidden_layer_sizes=cfg.hidden_layers,
        activation=cfg.activation,
        solver=cfg.solver,
        alpha=cfg.alpha,
        batch_size=cfg.batch_size,
        learning_rate_init=cfg.learning_rate_init,
        max_iter=cfg.max_iter,
        random_state=cfg.random_state,
        early_stopping=cfg.early_stopping,
        validation_fraction=cfg.validation_fraction,
        n_iter_no_change=cfg.n_iter_no_change,
        tol=cfg.tol,
    )
    model.fit(X_train_s, y_train_s)

    def predict(Xs: np.ndarray) -> np.ndarray:
        yp_s = model.predict(Xs)
        yp_s = np.asarray(yp_s, dtype=np.float64)
        if yp_s.ndim == 1:
            yp_s = yp_s[:, None]
        return y_scaler.inverse_transform(yp_s)

    y_train_pred = predict(X_train_s)
    y_val_pred = predict(X_val_s)
    y_test_pred = predict(X_test_s)

    metrics = {
        "train": summarize_targets(y_train, y_train_pred),
        "val": summarize_targets(y_val, y_val_pred),
        "test": summarize_targets(y_test, y_test_pred),
    }

    bundle = {
        "model": model,
        "x_scaler": x_scaler,
        "y_scaler": y_scaler,
        "target_names": TARGET_NAMES,
        "feature_dim": int(X.shape[1]),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "train_config": {
            **asdict(cfg),
            "dataset_dir": str(cfg.dataset_dir),
            "outdir": str(cfg.outdir),
            "hidden_layers": list(cfg.hidden_layers),
        },
        "dataset_manifest": manifest,
        "dataset_stats": {
            "num_samples": int(X.shape[0]),
            "feature_dim": int(X.shape[1]),
            "train_size": int(len(split_idx["train"])),
            "val_size": int(len(split_idx["val"])),
            "test_size": int(len(split_idx["test"])),
        },
        "metrics": metrics,
    }

    # Save artifacts
    joblib.dump(bundle, cfg.outdir / "mlp_sync_recovery.joblib")
    joblib.dump(x_scaler, cfg.outdir / "feature_scaler.joblib")
    joblib.dump(y_scaler, cfg.outdir / "target_scaler.joblib")
    save_json(
        cfg.outdir / "metrics.json",
        {
            "metrics": metrics,
            "dataset_stats": bundle["dataset_stats"],
            "created_utc": bundle["created_utc"],
            "n_iter_": int(getattr(model, "n_iter_", -1)),
            "best_validation_score_": float(getattr(model, "best_validation_score_", np.nan))
            if hasattr(model, "best_validation_score_")
            else None,
            "loss_": float(getattr(model, "loss_", np.nan)),
        },
    )
    save_json(
        cfg.outdir / "train_config.json",
        {
            **asdict(cfg),
            "dataset_dir": str(cfg.dataset_dir),
            "outdir": str(cfg.outdir),
            "hidden_layers": list(cfg.hidden_layers),
        },
    )

    pred_rows = build_prediction_rows(split_idx["test"], y_test, y_test_pred, feature_rows)
    save_predictions_csv(cfg.outdir / "predictions_test.csv", pred_rows)

    print("Training complete.")
    print(f"Dataset:   {cfg.dataset_dir}")
    print(f"Output:    {cfg.outdir}")
    print(f"Samples:   {X.shape[0]}")
    print(f"Features:  {X.shape[1]}")
    print(f"Split:     train={len(split_idx['train'])}, val={len(split_idx['val'])}, test={len(split_idx['test'])}")
    print(f"Layers:    {cfg.hidden_layers}")
    print(f"n_iter_:   {getattr(model, 'n_iter_', 'n/a')}")
    print("\nValidation metrics:")
    for name in TARGET_NAMES:
        m = metrics["val"][name]
        print(f"{name:>6} -> MAE: {m['mae']:.6f}, RMSE: {m['rmse']:.6f}, R2: {m['r2']:.6f}")
    print("\nTest metrics:")
    for name in TARGET_NAMES:
        m = metrics["test"][name]
        print(f"{name:>6} -> MAE: {m['mae']:.6f}, RMSE: {m['rmse']:.6f}, R2: {m['r2']:.6f}")


# -----------------------------
# CLI
# -----------------------------


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Train MLP regressor for sync recovery")
    parser.add_argument("--dataset-dir", type=str, default="data/generated/sync_dataset")
    parser.add_argument("--outdir", type=str, default="models/sync_recovery")

    parser.add_argument("--hidden-layers", type=str, default="256,256,128")
    parser.add_argument("--activation", type=str, default="relu", choices=["identity", "logistic", "tanh", "relu"])
    parser.add_argument("--solver", type=str, default="adam", choices=["lbfgs", "sgd", "adam"])
    parser.add_argument("--alpha", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate-init", type=float, default=1e-3)
    parser.add_argument("--max-iter", type=int, default=500)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--early-stopping", action="store_true")
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--n-iter-no-change", type=int, default=20)
    parser.add_argument("--tol", type=float, default=1e-4)

    # used only when feature_records.csv is unavailable or lacks split column
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)

    args = parser.parse_args()
    return TrainConfig(
        dataset_dir=Path(args.dataset_dir),
        outdir=Path(args.outdir),
        hidden_layers=parse_hidden_layers(args.hidden_layers),
        activation=args.activation,
        solver=args.solver,
        alpha=float(args.alpha),
        batch_size=int(args.batch_size),
        learning_rate_init=float(args.learning_rate_init),
        max_iter=int(args.max_iter),
        random_state=int(args.random_state),
        early_stopping=bool(args.early_stopping),
        validation_fraction=float(args.validation_fraction),
        n_iter_no_change=int(args.n_iter_no_change),
        tol=float(args.tol),
        train_ratio=float(args.train_ratio),
        val_ratio=float(args.val_ratio),
        test_ratio=float(args.test_ratio),
    )



def main() -> None:
    cfg = parse_args()
    fit_model(cfg)


if __name__ == "__main__":
    main()
