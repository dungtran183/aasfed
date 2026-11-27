#!/usr/bin/env python3
"""Generate the ten-seed run matrices of the mechanism study.

Seeds 42--51 match the replication count of the paper. Run IDs are stable so
that ``--resume`` reuses completed runs.
"""

from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "mechanism_study"
FIELDS = [
    "run_id", "experiment_family", "dataset", "alpha", "seed", "method",
    "attack_mode", "attack_clients", "beta",
]


def write(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[ok] {path.relative_to(ROOT)} rows={len(rows)}")


def ablation_rows(alpha: str, tag: str) -> list[dict[str, object]]:
    rows = []
    for seed in range(42, 52):
        for method, suffix in [
            ("AASFed", "FULL"),
            ("AASFed-NoMask", "NOMASK"),
            ("AASFed-NoEMA", "NOEMA"),
        ]:
            rows.append({
                "run_id": f"RAB_{tag}_S{seed}_{suffix}",
                "experiment_family": "ablation_components",
                "dataset": "FD001", "alpha": alpha, "seed": seed,
                "method": method, "attack_mode": "none", "attack_clients": 0, "beta": 1,
            })
    return rows


def compression_variant_rows() -> list[dict[str, object]]:
    return [{
        "run_id": f"RAB_F11F14_S{seed}",
        "experiment_family": "ablation_components",
        "dataset": "FD001", "alpha": "0.1", "seed": seed,
        "method": "AASFed", "attack_mode": "none", "attack_clients": 0, "beta": 1,
    } for seed in range(42, 52)]


def fang_aasfed_rows() -> list[dict[str, object]]:
    old = {
        (42, 1): "FNG_0016", (42, 2): "FNG_0026",
        (43, 1): "FNG_0052", (43, 2): "FNG_0062",
    }
    rows = []
    for seed in range(42, 52):
        for attackers in (1, 2):
            rows.append({
                "run_id": old.get((seed, attackers), f"FNG_R_AAS_S{seed}_F{attackers}"),
                "experiment_family": "robustness_byzantine",
                "dataset": "FD001", "alpha": "1.0", "seed": seed,
                "method": "AASFed", "attack_mode": "fang_trmean",
                "attack_clients": attackers, "beta": attackers,
            })
    return rows


def fang_baseline_rows() -> list[dict[str, object]]:
    old = {
        (42, "FedAvg", 1): "FNG_0010", (42, "FLTrust", 1): "FNG_0015",
        (42, "FedAvg", 2): "FNG_0019", (42, "FLTrust", 2): "FNG_0024",
        (43, "FedAvg", 1): "FNG_0046", (43, "FLTrust", 1): "FNG_0051",
        (43, "FedAvg", 2): "FNG_0055", (43, "FLTrust", 2): "FNG_0060",
    }
    rows = []
    for seed in range(42, 52):
        for attackers in (1, 2):
            for method in ("FedAvg", "FLTrust"):
                rows.append({
                    "run_id": old.get((seed, method, attackers), f"FNG_R_{method.upper()}_S{seed}_F{attackers}"),
                    "experiment_family": "robustness_byzantine",
                    "dataset": "FD001", "alpha": "1.0", "seed": seed,
                    "method": method, "attack_mode": "fang_trmean",
                    "attack_clients": attackers, "beta": 1,
                })
    return rows


def main() -> int:
    write(OUT / "ablation_alpha1_matrix.csv", ablation_rows("1.0", "A1"))
    write(OUT / "ablation_alpha01_matrix.csv", ablation_rows("0.1", "A01"))
    write(OUT / "compression_variants_matrix.csv", compression_variant_rows())
    write(OUT / "fang_aasfed_matrix.csv", fang_aasfed_rows())
    write(OUT / "fang_baselines_matrix.csv", fang_baseline_rows())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
