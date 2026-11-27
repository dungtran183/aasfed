#!/usr/bin/env python3
"""Summarize raw FL run results into paper-friendly tables."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize FL benchmark outputs")
    parser.add_argument("--input", type=Path, default=Path("artifacts/results/raw_run_results.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/results/summary"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(f"Input results not found: {args.input}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.input)
    df_ok = df[df["status"] == "ok"].copy()
    if df_ok.empty:
        raise RuntimeError("No successful runs found in input CSV")

    # Keep alpha as explicit string key so centralized rows with NA are not dropped.
    df_ok["alpha"] = df_ok["alpha"].fillna("NA").astype(str)

    # Primary summary (RMSE / Score mean +- std).
    primary_families = {"primary_centralized", "primary_federated"}
    primary = df_ok[df_ok["experiment_family"].isin(primary_families)].copy()

    summary = (
        primary.groupby(["dataset", "alpha", "method"], as_index=False)
        .agg(
            rmse_mean=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            score_mean=("score", "mean"),
            score_std=("score", "std"),
            n_runs=("run_id", "count"),
        )
        .sort_values(["dataset", "alpha", "rmse_mean"])
    )
    summary.to_csv(args.output_dir / "performance_summary.csv", index=False)

    # Ablation summary kept separate to avoid contaminating primary comparisons.
    ablation = df_ok[df_ok["experiment_family"] == "ablation"].copy()
    if not ablation.empty:
        ablation_summary = (
            ablation.groupby(["dataset", "alpha", "method"], as_index=False)
            .agg(
                rmse_mean=("rmse", "mean"),
                rmse_std=("rmse", "std"),
                score_mean=("score", "mean"),
                score_std=("score", "std"),
                n_runs=("run_id", "count"),
            )
            .sort_values(["dataset", "alpha", "rmse_mean"])
        )
        ablation_summary.to_csv(args.output_dir / "ablation_summary.csv", index=False)

    # Communication summary.
    comm = df_ok[df_ok["experiment_family"] == "systems_compression"].copy()
    if not comm.empty:
        comm_summary = (
            comm.groupby(["dataset", "alpha", "method"], as_index=False)
            .agg(
                raw_bytes_mean=("raw_bytes", "mean"),
                transmitted_bytes_mean=("transmitted_bytes", "mean"),
                compression_ratio_mean=("compression_ratio", "mean"),
                metadata_overhead_pct_mean=("metadata_overhead_pct", "mean"),
                n_runs=("run_id", "count"),
            )
            .sort_values(["dataset", "alpha"])
        )
        comm_summary.to_csv(args.output_dir / "communication_summary.csv", index=False)

    # Blockchain summary.
    blk = df_ok[df_ok["experiment_family"] == "systems_blockchain"].copy()
    if not blk.empty:
        blk_summary = (
            blk.groupby(["dataset", "alpha", "method"], as_index=False)
            .agg(
                blockchain_overhead_sec_mean=("blockchain_overhead_sec", "mean"),
                blockchain_overhead_sec_std=("blockchain_overhead_sec", "std"),
                train_seconds_mean=("train_seconds", "mean"),
                n_runs=("run_id", "count"),
            )
            .sort_values(["dataset", "alpha"])
        )
        blk_summary.to_csv(args.output_dir / "blockchain_summary.csv", index=False)

    # Byzantine robustness summary.
    byz = df_ok[df_ok["experiment_family"].str.contains("robustness")].copy()
    if not byz.empty:
        byz_summary = (
            byz.groupby(["dataset", "alpha", "method", "attack_mode", "attack_clients", "beta"], as_index=False)
            .agg(
                rmse_mean=("rmse", "mean"),
                rmse_std=("rmse", "std"),
                n_runs=("run_id", "count"),
            )
            .sort_values(["attack_mode", "attack_clients", "beta"])
        )
        byz_summary.to_csv(args.output_dir / "byzantine_summary.csv", index=False)

    # High-level KPI json for manuscript claim sync.
    kpi = {
        "total_successful_runs": int(len(df_ok)),
        "total_failed_runs": int((df["status"] != "ok").sum()),
        "datasets": sorted(df_ok["dataset"].unique().tolist()),
        "methods": sorted(df_ok["method"].unique().tolist()),
        "alpha_values": sorted([str(x) for x in df_ok["alpha"].unique().tolist()]),
        "rmse_global_mean": float(df_ok["rmse"].mean()),
        "rmse_global_std": float(df_ok["rmse"].std(ddof=0)),
    }
    pd.Series(kpi).to_json(args.output_dir / "kpi_overview.json", indent=2)

    print(f"[ok] Summary directory: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
