#!/usr/bin/env python3
"""Offline sensitivity sweep of the quarantine threshold theta_q.

The quarantine verdict (Definition 2.3) is an audit flag computed from each
record's trim rate; it does not change the aggregate. A single training run
with ``--trim-log-dir`` therefore suffices to evaluate every threshold after
the fact. This script joins the per-round trim logs with the run matrix and
reports, for each threshold, the fraction of honest records and of attacker
records that would be quarantined.

    python scripts/analyze_quarantine_sweep.py \
        --trim-log-dir artifacts/federated_campaign/trim_logs \
        --run-matrix artifacts/run_matrix.csv \
        --output artifacts/results/quarantine_sweep.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_THRESHOLDS = "0.3,0.4,0.5,0.6,0.7,0.8,0.9,auto"


def load_logs(log_dir: Path) -> pd.DataFrame:
    frames = []
    for path in sorted(log_dir.glob("*.csv")):
        df = pd.read_csv(path)
        df["run_id"] = path.stem
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"No trim logs found under {log_dir}")
    return pd.concat(frames, ignore_index=True)


def verdicts(df: pd.DataFrame, spec: str) -> pd.Series:
    if spec == "auto":
        median = df.groupby(["run_id", "round"])["trim_rate"].transform("median")
        theta = 0.5 * (1.0 + median)
        return df["trim_rate"] > theta
    return df["trim_rate"] > float(spec)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trim-log-dir", type=Path, required=True)
    parser.add_argument("--run-matrix", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--thresholds", default=DEFAULT_THRESHOLDS)
    args = parser.parse_args()

    logs = load_logs(args.trim_log_dir)
    matrix = pd.read_csv(args.run_matrix, keep_default_na=False)
    logs = logs.merge(
        matrix[["run_id", "dataset", "alpha", "method", "attack_mode", "attack_clients", "beta"]],
        on="run_id",
        how="left",
    )
    keys = ["dataset", "alpha", "method", "attack_mode", "attack_clients", "beta"]
    rows = []
    for spec in [t.strip() for t in args.thresholds.split(",") if t.strip()]:
        flagged = verdicts(logs, spec)
        tmp = logs.assign(flagged=flagged.astype(int))
        for key, grp in tmp.groupby(keys):
            honest = grp[grp["is_attacker"] == 0]
            attack = grp[grp["is_attacker"] == 1]
            rows.append(
                {
                    **dict(zip(keys, key)),
                    "threshold": spec,
                    "honest_records": len(honest),
                    "honest_quarantine_rate": float(honest["flagged"].mean()) if len(honest) else np.nan,
                    "attacker_records": len(attack),
                    "attacker_quarantine_rate": float(attack["flagged"].mean()) if len(attack) else np.nan,
                    "median_honest_trim_rate": float(honest["trim_rate"].median()) if len(honest) else np.nan,
                    "median_attacker_trim_rate": float(attack["trim_rate"].median()) if len(attack) else np.nan,
                    "runs": grp["run_id"].nunique(),
                }
            )
    out = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(f"[ok] wrote {len(out)} rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
