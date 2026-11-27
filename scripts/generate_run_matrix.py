#!/usr/bin/env python3
"""Generate the canonical AASFed run matrix as a CSV.

The matrix declares one row per (dataset, alpha, seed, method) tuple plus the
Byzantine-robustness sweep, exactly matching the experimental setup of the
manuscript. ``run_fl_cnn_lstm.py`` consumes this CSV and produces the per-run
metrics that feed every figure and table in the paper.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

DATASETS = ["FD001", "FD004"]
ALPHAS = [10.0, 1.0, 0.5, 0.1]
SEEDS = list(range(42, 52))  # ten seeds, 42 .. 51
FEDERATED_METHODS = [
    "FedAvg",
    "FedProx",
    "SCAFFOLD",
    "DAG-FL",
    "FedCompass",
    "AASFed",
    "AASFed-NoEF",
    "AASFed-NoByz",
]
# Component ablations: the trim-acknowledgement mask
# and the adaptive residual decay are removed one at a time.
ABLATION_METHODS = [
    "AASFed-NoMask",
    "AASFed-NoEMA",
]
BYZANTINE_METHODS = [
    "FedAvg",
    "AASFed-Median",
    "AASFed-MultiKrum",
    "AASFed-Bulyan",
    "GeoFed",
    "FLTrust",
]
BYZANTINE_ATTACKS = ["sign_flip", "alie", "label_flip", "scaled", "ipm", "fang_trmean"]
PAPER_BYZANTINE_ATTACKS = ["sign_flip", "alie", "label_flip", "scaled", "ipm"]
BYZANTINE_FRACTIONS = [0, 1, 2, 3]
BYZANTINE_BETAS = [1, 2, 3]


def primary_rows() -> Iterable[Tuple[str, ...]]:
    rid = 0
    # Heterogeneity-independent centralized reference: 2 datasets x 10 seeds.
    for dataset in DATASETS:
        for seed in SEEDS:
            rid += 1
            yield (
                f"CEN_{rid:04d}",
                "primary_centralized",
                dataset,
                "NA",
                f"{seed}",
                "Centralized",
                "none",
                "0",
                "1",
            )
    rid = 0
    for dataset in DATASETS:
        for alpha in ALPHAS:
            for seed in SEEDS:
                for method in FEDERATED_METHODS:
                    rid += 1
                    yield (
                        f"PRI_{rid:04d}",
                        "primary_federated",
                        dataset,
                        f"{alpha}",
                        f"{seed}",
                        method,
                        "none",
                        "0",
                        "1",
                    )


def ablation_rows() -> Iterable[Tuple[str, ...]]:
    rid = 0
    for dataset in DATASETS:
        for alpha in ALPHAS:
            for seed in SEEDS:
                for method in ABLATION_METHODS:
                    rid += 1
                    yield (
                        f"ABL_{rid:04d}",
                        "ablation_components",
                        dataset,
                        f"{alpha}",
                        f"{seed}",
                        method,
                        "none",
                        "0",
                        "1",
                    )


def supplemental_rows(prefix: str, family: str, dataset: str, alpha: str) -> Iterable[Tuple[str, ...]]:
    rid = 0
    methods = ["Centralized", *FEDERATED_METHODS]
    for seed in SEEDS:
        for method in methods:
            rid += 1
            yield (
                f"{prefix}_{rid:04d}", family, dataset, "NA" if method == "Centralized" else alpha,
                f"{seed}", method, "none", "0", "1",
            )


def byzantine_rows(attacks: Sequence[str], prefix: str = "BYZ") -> Iterable[Tuple[str, ...]]:
    rid = 0
    for dataset in ["FD001"]:
        for seed in SEEDS:
            for attack in attacks:
                for f in BYZANTINE_FRACTIONS:
                    for method in BYZANTINE_METHODS:
                        rid += 1
                        yield (
                            f"{prefix}_{rid:04d}",
                            "robustness_byzantine",
                            dataset,
                            "1.0",
                            f"{seed}",
                            method,
                            attack,
                            f"{f}",
                            "1",
                        )
                    for beta in BYZANTINE_BETAS:
                        rid += 1
                        yield (
                            f"{prefix}_{rid:04d}",
                            "robustness_byzantine",
                            dataset,
                            "1.0",
                            f"{seed}",
                            "AASFed",
                            attack,
                            f"{f}",
                            f"{beta}",
                        )


HEADER = (
    "run_id",
    "experiment_family",
    "dataset",
    "alpha",
    "seed",
    "method",
    "attack_mode",
    "attack_clients",
    "beta",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/run_matrix.csv"))
    parser.add_argument("--summary-output", type=Path, default=None,
                        help="Optional JSON file with row counts per experiment family")
    parser.add_argument(
        "--profile", choices=["paper", "extended"], default="paper",
        help="paper: manuscript campaign; extended: add R1 component ablations and Fang attack",
    )
    parser.add_argument("--tft-output", type=Path, default=None,
                        help="Optional supplemental FD004 alpha=1.0 TFT matrix")
    parser.add_argument("--ncmapss-output", type=Path, default=None,
                        help="Optional supplemental N-CMAPSS DS02 matrix")
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows: List[Tuple[str, ...]] = list(primary_rows()) + list(byzantine_rows(PAPER_BYZANTINE_ATTACKS))
    if args.profile == "extended":
        rows += list(ablation_rows())
        rows += list(byzantine_rows(["fang_trmean"], prefix="FNG"))
    with args.output.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        writer.writerows(rows)
    print(f"[ok] wrote {len(rows)} run rows to {args.output}")
    if args.summary_output is not None:
        import json
        from collections import Counter

        counts = Counter(row[1] for row in rows)
        args.summary_output.parent.mkdir(parents=True, exist_ok=True)
        args.summary_output.write_text(json.dumps({"total": len(rows), "by_family": dict(counts)}, indent=2))
    for path, extra_rows in [
        (args.tft_output, list(supplemental_rows("TFT", "backbone_tft", "FD004", "1.0"))),
        (args.ncmapss_output, list(supplemental_rows("NCM", "cross_dataset_ncmapss", "N-CMAPSS-DS02", "NA"))),
    ]:
        if path is None:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(HEADER)
            writer.writerows(extra_rows)
        print(f"[ok] wrote {len(extra_rows)} supplemental rows to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
