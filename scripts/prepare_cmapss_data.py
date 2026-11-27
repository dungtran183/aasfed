#!/usr/bin/env python3
"""Prepare C-MAPSS data for AASFed experiments.

Pipeline:
1. Load train/test/RUL files for a subset (FD001..FD004)
2. Select sensors and apply min-max scaling (fit on train only)
3. Compute capped RUL labels
4. Build sliding-window samples for train and test
5. Partition train engines across clients with Dirichlet(alpha)
6. Save compressed artifacts and manifest JSON
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd


SUPPORTED_SUBSETS = {"FD001", "FD002", "FD003", "FD004"}


def sensor_columns() -> List[str]:
    return [f"sensor_{i}" for i in range(1, 22)]


def column_names() -> List[str]:
    return ["unit", "cycle", "op_setting_1", "op_setting_2", "op_setting_3", *sensor_columns()]


@dataclass
class WindowData:
    X: np.ndarray
    y: np.ndarray
    unit: np.ndarray
    cycle_end: np.ndarray


def parse_int_list(raw: str) -> List[int]:
    if not raw.strip():
        return []
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare C-MAPSS subset for federated experiments")
    parser.add_argument("--data-dir", type=Path, default=Path("CMAPSSData"))
    parser.add_argument("--subset", type=str, default="FD001")
    parser.add_argument("--window-size", type=int, default=30)
    parser.add_argument("--max-rul", type=int, default=125)
    parser.add_argument("--num-clients", type=int, default=10)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--drop-sensors",
        type=str,
        default="1,5,6,10,16,18,19",
        help="1-based sensor indices to drop (comma-separated)",
    )
    parser.add_argument("--output-root", type=Path, default=Path("artifacts/preprocessed"))
    parser.add_argument("--dry-run", action="store_true", help="Compute and print summary without writing files")
    parser.add_argument(
        "--multi-regime",
        action="store_true",
        help="Scale features separately by rounded operating-regime tuple (recommended for FD002/FD004)",
    )
    parser.add_argument(
        "--pad-short-sequences",
        dest="pad_short_sequences",
        action="store_true",
        help="Pad short trajectories to retain all engines in window outputs",
    )
    parser.add_argument(
        "--no-pad-short-sequences",
        dest="pad_short_sequences",
        action="store_false",
        help="Drop trajectories shorter than window size",
    )
    parser.set_defaults(pad_short_sequences=True)
    return parser.parse_args()


def load_subset(data_dir: Path, subset: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if subset not in SUPPORTED_SUBSETS:
        raise ValueError(f"Unsupported subset: {subset}")

    train_path = data_dir / f"train_{subset}.txt"
    test_path = data_dir / f"test_{subset}.txt"
    rul_path = data_dir / f"RUL_{subset}.txt"

    for p in [train_path, test_path, rul_path]:
        if not p.exists():
            raise FileNotFoundError(f"Missing required file: {p}")

    train_df = pd.read_csv(train_path, sep=r"\s+", header=None)
    test_df = pd.read_csv(test_path, sep=r"\s+", header=None)
    rul_df = pd.read_csv(rul_path, sep=r"\s+", header=None)

    train_df = train_df.iloc[:, :26].copy()
    test_df = test_df.iloc[:, :26].copy()

    train_df.columns = column_names()
    test_df.columns = column_names()

    rul_df = rul_df.iloc[:, :1].copy()
    rul_df.columns = ["rul_at_last_cycle"]
    rul_df["unit"] = np.arange(1, len(rul_df) + 1)

    return train_df, test_df, rul_df


def select_feature_columns(drop_sensors: Sequence[int]) -> List[str]:
    invalid = [idx for idx in drop_sensors if idx < 1 or idx > 21]
    if invalid:
        raise ValueError(f"Invalid sensor index in --drop-sensors: {invalid}")

    drop_names = {f"sensor_{idx}" for idx in drop_sensors}
    return [col for col in sensor_columns() if col not in drop_names]


def minmax_scale(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: Sequence[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, List[float]]]:
    train_vals = train_df.loc[:, feature_cols].to_numpy(dtype=np.float32)
    test_vals = test_df.loc[:, feature_cols].to_numpy(dtype=np.float32)

    min_vals = train_vals.min(axis=0)
    max_vals = train_vals.max(axis=0)
    denom = max_vals - min_vals
    denom[denom < 1e-12] = 1.0

    train_scaled = (train_vals - min_vals) / denom
    test_scaled = (test_vals - min_vals) / denom

    train_df = train_df.copy()
    test_df = test_df.copy()

    # Assign per column to avoid dtype conflicts with pandas integer blocks.
    for idx, col in enumerate(feature_cols):
        train_df[col] = train_scaled[:, idx].astype(np.float32)
        test_df[col] = test_scaled[:, idx].astype(np.float32)

    scaler_state = {
        "feature_cols": list(feature_cols),
        "min": min_vals.astype(float).tolist(),
        "max": max_vals.astype(float).tolist(),
    }

    return train_df, test_df, scaler_state


def add_operating_regime(df: pd.DataFrame, decimals: int = 2) -> pd.DataFrame:
    df = df.copy()
    regime_cols = ["op_setting_1", "op_setting_2", "op_setting_3"]
    rounded = df.loc[:, regime_cols].round(decimals)
    keys = rounded.astype(str).agg("|".join, axis=1)
    df["operating_regime"] = keys.astype(str)
    return df


def minmax_scale_by_regime(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: Sequence[str],
    decimals: int = 2,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    """Apply min-max scaling separately for each operating-regime tuple.

    Test regimes that were absent from training fall back to the global train
    scaler, which keeps the transform deterministic while avoiding leakage.
    """
    train_df = add_operating_regime(train_df, decimals=decimals)
    test_df = add_operating_regime(test_df, decimals=decimals)

    train_vals = train_df.loc[:, feature_cols].to_numpy(dtype=np.float32)
    global_min = train_vals.min(axis=0)
    global_max = train_vals.max(axis=0)
    global_denom = global_max - global_min
    global_denom[global_denom < 1e-12] = 1.0

    regime_state: Dict[str, Dict[str, List[float]]] = {}

    def scale_frame(df: pd.DataFrame, fit: bool) -> pd.DataFrame:
        out = df.copy()
        scaled_all = np.zeros((len(out), len(feature_cols)), dtype=np.float32)
        for regime, idx in out.groupby("operating_regime").groups.items():
            idx_list = list(idx)
            vals = out.loc[idx_list, feature_cols].to_numpy(dtype=np.float32)
            key = str(regime)
            if fit:
                min_vals = vals.min(axis=0)
                max_vals = vals.max(axis=0)
                denom = max_vals - min_vals
                denom[denom < 1e-12] = 1.0
                regime_state[key] = {
                    "min": min_vals.astype(float).tolist(),
                    "max": max_vals.astype(float).tolist(),
                }
            elif key in regime_state:
                min_vals = np.asarray(regime_state[key]["min"], dtype=np.float32)
                max_vals = np.asarray(regime_state[key]["max"], dtype=np.float32)
                denom = max_vals - min_vals
                denom[denom < 1e-12] = 1.0
            else:
                min_vals = global_min
                denom = global_denom
            scaled_all[out.index.get_indexer(idx_list)] = (vals - min_vals) / denom

        for col_idx, col in enumerate(feature_cols):
            out[col] = scaled_all[:, col_idx].astype(np.float32)
        return out

    train_scaled = scale_frame(train_df, fit=True)
    test_scaled = scale_frame(test_df, fit=False)
    scaler_state = {
        "feature_cols": list(feature_cols),
        "mode": "per_operating_regime",
        "round_decimals": decimals,
        "global_min": global_min.astype(float).tolist(),
        "global_max": global_max.astype(float).tolist(),
        "regimes": regime_state,
    }
    return train_scaled, test_scaled, scaler_state


def add_train_rul(train_df: pd.DataFrame, max_rul: int) -> pd.DataFrame:
    train_df = train_df.copy()
    max_cycle = train_df.groupby("unit")["cycle"].transform("max")
    train_df["rul"] = (max_cycle - train_df["cycle"]).clip(upper=max_rul).astype(np.int32)
    return train_df


def add_test_rul(test_df: pd.DataFrame, rul_df: pd.DataFrame, max_rul: int) -> pd.DataFrame:
    test_df = test_df.copy()
    rul_map = dict(zip(rul_df["unit"].astype(int), rul_df["rul_at_last_cycle"].astype(int)))
    max_cycle = test_df.groupby("unit")["cycle"].transform("max")
    future_rul = test_df["unit"].map(rul_map)
    test_df["rul"] = (max_cycle + future_rul - test_df["cycle"]).clip(upper=max_rul).astype(np.int32)
    return test_df


def pad_to_window(
    features: np.ndarray,
    labels: np.ndarray,
    cycles: np.ndarray,
    window_size: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(features) >= window_size:
        return features, labels, cycles

    pad_count = window_size - len(features)
    pad_features = np.repeat(features[[0]], pad_count, axis=0)
    pad_labels = np.repeat(labels[0], pad_count)
    pad_cycles = np.repeat(cycles[0], pad_count)
    return (
        np.vstack([pad_features, features]),
        np.concatenate([pad_labels, labels]),
        np.concatenate([pad_cycles, cycles]),
    )


def build_windows(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    window_size: int,
    pad_short_sequences: bool,
) -> WindowData:
    X_parts: List[np.ndarray] = []
    y_parts: List[np.ndarray] = []
    unit_parts: List[np.ndarray] = []
    cycle_parts: List[np.ndarray] = []

    for unit, g in df.groupby("unit", sort=True):
        g = g.sort_values("cycle")
        features = g.loc[:, feature_cols].to_numpy(dtype=np.float32)
        labels = g["rul"].to_numpy(dtype=np.int32)
        cycles = g["cycle"].to_numpy(dtype=np.int32)

        if len(g) < window_size:
            if not pad_short_sequences:
                continue
            features, labels, cycles = pad_to_window(features, labels, cycles, window_size)

        for end in range(window_size - 1, len(features)):
            start = end - window_size + 1
            X_parts.append(features[start : end + 1])
            y_parts.append(np.array(labels[end], dtype=np.int32))
            unit_parts.append(np.array(int(unit), dtype=np.int32))
            cycle_parts.append(np.array(int(cycles[end]), dtype=np.int32))

    if not X_parts:
        return WindowData(
            X=np.zeros((0, window_size, len(feature_cols)), dtype=np.float32),
            y=np.zeros((0,), dtype=np.int32),
            unit=np.zeros((0,), dtype=np.int32),
            cycle_end=np.zeros((0,), dtype=np.int32),
        )

    return WindowData(
        X=np.stack(X_parts, axis=0),
        y=np.array(y_parts, dtype=np.int32),
        unit=np.array(unit_parts, dtype=np.int32),
        cycle_end=np.array(cycle_parts, dtype=np.int32),
    )


def build_last_windows(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    window_size: int,
    pad_short_sequences: bool,
) -> WindowData:
    X_parts: List[np.ndarray] = []
    y_parts: List[np.ndarray] = []
    unit_parts: List[np.ndarray] = []
    cycle_parts: List[np.ndarray] = []

    for unit, g in df.groupby("unit", sort=True):
        g = g.sort_values("cycle")
        if len(g) < window_size:
            if not pad_short_sequences:
                continue

        features = g.loc[:, feature_cols].to_numpy(dtype=np.float32)
        labels = g["rul"].to_numpy(dtype=np.int32)
        cycles = g["cycle"].to_numpy(dtype=np.int32)

        if len(g) < window_size:
            features, labels, cycles = pad_to_window(features, labels, cycles, window_size)

        X_parts.append(features[-window_size:])
        y_parts.append(np.array(labels[-1], dtype=np.int32))
        unit_parts.append(np.array(int(unit), dtype=np.int32))
        cycle_parts.append(np.array(int(cycles[-1]), dtype=np.int32))

    if not X_parts:
        return WindowData(
            X=np.zeros((0, window_size, len(feature_cols)), dtype=np.float32),
            y=np.zeros((0,), dtype=np.int32),
            unit=np.zeros((0,), dtype=np.int32),
            cycle_end=np.zeros((0,), dtype=np.int32),
        )

    return WindowData(
        X=np.stack(X_parts, axis=0),
        y=np.array(y_parts, dtype=np.int32),
        unit=np.array(unit_parts, dtype=np.int32),
        cycle_end=np.array(cycle_parts, dtype=np.int32),
    )


def dirichlet_engine_partition(
    engine_ids: Sequence[int],
    num_clients: int,
    alpha: float,
    seed: int,
    stratification_bins: int = 5,
) -> Dict[int, List[int]]:
    """Partition whole trajectories with a stratified Dirichlet draw.

    ``engine_ids`` may contain one entry per cycle/window. Its occurrence count
    is a deterministic proxy for trajectory length (initial uncapped RUL).
    Engines are rank-binned into quantile strata before each stratum is
    independently allocated across clients.
    """
    if alpha <= 0:
        raise ValueError(f"alpha must be positive, got {alpha}")
    if num_clients <= 0:
        raise ValueError(f"num_clients must be positive, got {num_clients}")
    if stratification_bins <= 0:
        raise ValueError(f"stratification_bins must be positive, got {stratification_bins}")

    ids = np.asarray([int(x) for x in engine_ids], dtype=np.int32)
    unique_engines = np.array(sorted(set(int(x) for x in engine_ids)), dtype=np.int32)
    if len(unique_engines) < num_clients:
        raise ValueError(
            f"Cannot assign at least one engine per client: engines={len(unique_engines)}, clients={num_clients}"
        )

    counts_by_engine = {int(engine): int(np.count_nonzero(ids == engine)) for engine in unique_engines}
    ranked = np.asarray(
        sorted(unique_engines.tolist(), key=lambda engine: (counts_by_engine[int(engine)], int(engine))),
        dtype=np.int32,
    )
    strata = [chunk for chunk in np.array_split(ranked, min(stratification_bins, len(ranked))) if len(chunk)]
    rng = np.random.default_rng(seed)
    partitions: Dict[int, List[int]] = {i: [] for i in range(num_clients)}

    for stratum in strata:
        shuffled = rng.permutation(stratum)
        proportions = rng.dirichlet([alpha] * num_clients)
        allocation = rng.multinomial(len(shuffled), proportions)
        start = 0
        for client_id, count in enumerate(allocation):
            end = start + int(count)
            partitions[client_id].extend(shuffled[start:end].astype(int).tolist())
            start = end

    # Low-alpha draws can leave a client empty. Rebalance one complete
    # trajectory from the largest donor without breaking trajectory locality.
    for client_id in range(num_clients):
        if partitions[client_id]:
            continue
        donor = max(range(num_clients), key=lambda cid: len(partitions[cid]))
        if len(partitions[donor]) <= 1:
            raise RuntimeError("Could not produce a non-empty trajectory partition for every client")
        move_idx = int(rng.integers(0, len(partitions[donor])))
        partitions[client_id].append(partitions[donor].pop(move_idx))

    for client_id in partitions:
        partitions[client_id].sort()

    return partitions


def compute_partition_sample_counts(
    train_windows: WindowData,
    partitions: Dict[int, List[int]],
) -> Dict[int, int]:
    sample_counts: Dict[int, int] = {}
    unit_array = train_windows.unit
    for client_id, engines in partitions.items():
        if not engines:
            sample_counts[client_id] = 0
            continue
        engine_set = set(engines)
        count = int(sum(1 for u in unit_array if int(u) in engine_set))
        sample_counts[client_id] = count
    return sample_counts


def partition_wasserstein_diagnostic(
    train_windows: WindowData,
    partitions: Dict[int, List[int]],
    quantile_points: int = 1024,
) -> float:
    """Median pairwise empirical 2-Wasserstein distance, normalised by sigma_y."""
    unit = train_windows.unit
    labels = train_windows.y.astype(np.float64)
    sigma = float(labels.std())
    if sigma <= 0:
        return 0.0
    q = np.linspace(0.0, 1.0, max(2, int(quantile_points)))
    quantiles = []
    for client_id in sorted(partitions):
        mask = np.isin(unit, np.asarray(partitions[client_id], dtype=unit.dtype))
        if not np.any(mask):
            continue
        quantiles.append(np.quantile(labels[mask], q))
    distances = [
        float(np.sqrt(np.mean((quantiles[i] - quantiles[j]) ** 2))) / sigma
        for i in range(len(quantiles))
        for j in range(i + 1, len(quantiles))
    ]
    return float(np.median(distances)) if distances else 0.0


def save_window_npz(path: Path, data: WindowData, feature_cols: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        X=data.X,
        y=data.y,
        unit=data.unit,
        cycle_end=data.cycle_end,
        feature_cols=np.array(list(feature_cols)),
    )


def main() -> int:
    args = parse_args()
    drop_sensors = parse_int_list(args.drop_sensors)

    train_df, test_df, rul_df = load_subset(args.data_dir, args.subset)
    feature_cols = select_feature_columns(drop_sensors)

    if args.multi_regime:
        train_df, test_df, scaler_state = minmax_scale_by_regime(train_df, test_df, feature_cols)
    else:
        train_df, test_df, scaler_state = minmax_scale(train_df, test_df, feature_cols)
    train_df = add_train_rul(train_df, args.max_rul)
    test_df = add_test_rul(test_df, rul_df, args.max_rul)

    train_windows = build_windows(
        train_df,
        feature_cols,
        args.window_size,
        pad_short_sequences=args.pad_short_sequences,
    )
    test_windows_all = build_windows(
        test_df,
        feature_cols,
        args.window_size,
        pad_short_sequences=args.pad_short_sequences,
    )
    test_windows_last = build_last_windows(
        test_df,
        feature_cols,
        args.window_size,
        pad_short_sequences=args.pad_short_sequences,
    )

    partitions = dirichlet_engine_partition(
        engine_ids=train_df["unit"].tolist(),
        num_clients=args.num_clients,
        alpha=args.alpha,
        seed=args.seed,
    )
    partition_sample_counts = compute_partition_sample_counts(train_windows, partitions)
    wasserstein_w2_over_sigma = partition_wasserstein_diagnostic(train_windows, partitions)

    out_dir = args.output_root / args.subset / f"alpha_{args.alpha:.1f}_seed_{args.seed}"

    manifest = {
        "subset": args.subset,
        "window_size": args.window_size,
        "max_rul": args.max_rul,
        "num_clients": args.num_clients,
        "alpha": args.alpha,
        "seed": args.seed,
        "pad_short_sequences": args.pad_short_sequences,
        "multi_regime": args.multi_regime,
        "drop_sensors": drop_sensors,
        "feature_cols": feature_cols,
        "scaler": scaler_state,
        "train_shape": list(train_windows.X.shape),
        "test_all_shape": list(test_windows_all.X.shape),
        "test_last_shape": list(test_windows_last.X.shape),
        "partition": {
            str(client_id): {
                "num_engines": len(engines),
                "num_samples": partition_sample_counts[client_id],
                "engines": engines,
            }
            for client_id, engines in partitions.items()
        },
        "partition_wasserstein_median_pairwise_w2_over_sigma_y": wasserstein_w2_over_sigma,
    }

    if not args.dry_run:
        save_window_npz(out_dir / "train_windows.npz", train_windows, feature_cols)
        save_window_npz(out_dir / "test_windows_all.npz", test_windows_all, feature_cols)
        save_window_npz(out_dir / "test_windows_last.npz", test_windows_last, feature_cols)
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "partition.json").open("w", encoding="utf-8") as f:
            json.dump(partitions, f, indent=2)
        with (out_dir / "manifest.json").open("w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

    print("[ok] subset:", args.subset)
    print("[ok] feature_count:", len(feature_cols))
    print("[ok] train windows:", train_windows.X.shape)
    print("[ok] test windows (all):", test_windows_all.X.shape)
    print("[ok] test windows (last):", test_windows_last.X.shape)
    print("[ok] partition sample counts:", partition_sample_counts)
    print("[ok] median pairwise W2 / sigma_y:", f"{wasserstein_w2_over_sigma:.4f}")
    if args.dry_run:
        print("[ok] dry run complete (no files written)")
    else:
        print("[ok] output dir:", out_dir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
