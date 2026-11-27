#!/usr/bin/env python3
"""Generate Wilcoxon signed-rank tests and Cliff's delta effect sizes.

Input must be a raw campaign CSV with one row per run and at least:
dataset, alpha, seed, method, rmse, status.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Iterable, List

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def parse_list(raw: str) -> List[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute federated statistical tests")
    parser.add_argument("--input", type=Path, default=Path("artifacts/federated_campaign/raw_results.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/stats"))
    parser.add_argument("--metric", default="rmse")
    parser.add_argument("--reference", default="AASFed")
    parser.add_argument("--baselines", default="FedAvg,FedProx,SCAFFOLD,DAG-FL,FedCompass")
    parser.add_argument("--families", default="primary_federated")
    parser.add_argument("--min-pairs", type=int, default=5)
    return parser.parse_args()


def cliffs_delta(reference: np.ndarray, baseline: np.ndarray) -> float:
    wins = 0
    losses = 0
    for x in reference:
        diffs = x - baseline
        wins += int((diffs < 0).sum())
        losses += int((diffs > 0).sum())
    denom = max(1, reference.size * baseline.size)
    return float((wins - losses) / denom)


def holm_adjust(p_values: Iterable[float]) -> List[float]:
    indexed = [(idx, p) for idx, p in enumerate(p_values)]
    finite = [(idx, p) for idx, p in indexed if not math.isnan(p)]
    adjusted = [math.nan for _ in indexed]
    m = len(finite)
    running_max = 0.0
    for rank, (idx, p_value) in enumerate(sorted(finite, key=lambda item: item[1]), start=1):
        candidate = min(1.0, (m - rank + 1) * p_value)
        running_max = max(running_max, candidate)
        adjusted[idx] = running_max
    return adjusted


def paired_vectors(df: pd.DataFrame, dataset: str, alpha: object, reference: str, baseline: str, metric: str) -> tuple[np.ndarray, np.ndarray, List[int]]:
    subset = df[(df["dataset"] == dataset) & (df["alpha"].astype(str) == str(alpha))]
    ref = subset[subset["method"] == reference][["seed", metric]].rename(columns={metric: "reference"})
    base = subset[subset["method"] == baseline][["seed", metric]].rename(columns={metric: "baseline"})
    paired = ref.merge(base, on="seed", how="inner").sort_values("seed")
    return (
        paired["reference"].to_numpy(dtype=np.float64),
        paired["baseline"].to_numpy(dtype=np.float64),
        paired["seed"].astype(int).tolist(),
    )


def wilcoxon_p(reference_values: np.ndarray, baseline_values: np.ndarray, min_pairs: int) -> float:
    if len(reference_values) < min_pairs:
        return math.nan
    if np.allclose(reference_values, baseline_values):
        return 1.0
    try:
        return float(wilcoxon(reference_values, baseline_values, alternative="less").pvalue)
    except ValueError:
        return math.nan


def main() -> int:
    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(f"Campaign CSV not found: {args.input}")
    if args.metric not in pd.read_csv(args.input, nrows=0).columns:
        raise ValueError(f"Metric column not found: {args.metric}")

    df = pd.read_csv(args.input, keep_default_na=False)
    if "status" in df.columns:
        df = df[df["status"] == "ok"].copy()
    if args.families and "experiment_family" in df.columns:
        df = df[df["experiment_family"].isin(set(parse_list(args.families)))].copy()
    df[args.metric] = pd.to_numeric(df[args.metric], errors="coerce")
    df = df.dropna(subset=[args.metric, "dataset", "alpha", "seed", "method"])

    baselines = parse_list(args.baselines)
    rows = []
    for dataset in sorted(df["dataset"].astype(str).unique()):
        for alpha in sorted(df[df["dataset"] == dataset]["alpha"].astype(str).unique(), key=lambda x: float(x) if x.replace(".", "", 1).isdigit() else x):
            for baseline in baselines:
                ref_values, base_values, seeds = paired_vectors(df, dataset, alpha, args.reference, baseline, args.metric)
                if len(ref_values) == 0:
                    continue
                p_raw = wilcoxon_p(ref_values, base_values, args.min_pairs)
                delta = cliffs_delta(ref_values, base_values)
                rows.append(
                    {
                        "dataset": dataset,
                        "alpha": alpha,
                        "reference": args.reference,
                        "baseline": baseline,
                        "metric": args.metric,
                        "n_pairs": len(ref_values),
                        "seeds": ";".join(str(seed) for seed in seeds),
                        "reference_mean": float(np.mean(ref_values)),
                        "baseline_mean": float(np.mean(base_values)),
                        "mean_delta_reference_minus_baseline": float(np.mean(ref_values - base_values)),
                        "p_raw": p_raw,
                        "cliff_delta": delta,
                    }
                )

    out = pd.DataFrame(rows)
    if len(out) > 0:
        out["p_holm"] = holm_adjust(out["p_raw"].tolist())
        out["significant_at_0.05"] = out["p_holm"].apply(lambda value: bool(not math.isnan(value) and value < 0.05))
    else:
        out = pd.DataFrame(
            columns=[
                "dataset",
                "alpha",
                "reference",
                "baseline",
                "metric",
                "n_pairs",
                "seeds",
                "reference_mean",
                "baseline_mean",
                "mean_delta_reference_minus_baseline",
                "p_raw",
                "cliff_delta",
                "p_holm",
                "significant_at_0.05",
            ]
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output_dir / "effect_sizes.csv", index=False)
    for dataset in sorted(out["dataset"].astype(str).unique()) if len(out) else []:
        safe_dataset = dataset.lower()
        out[out["dataset"] == dataset].to_csv(args.output_dir / f"wilcoxon_{safe_dataset}.csv", index=False)

    print(f"[ok] wrote {len(out)} comparisons to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
