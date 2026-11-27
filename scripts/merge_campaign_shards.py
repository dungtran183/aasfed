#!/usr/bin/env python3
"""Merge and validate independently written Slurm campaign shards."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shard-root", type=Path, required=True)
    p.add_argument("--result-name", required=True,
                   help="CSV basename, for example primary_results.csv")
    p.add_argument("--matrix", type=Path, required=True)
    p.add_argument("--families", required=True, help="Comma-separated expected experiment families")
    p.add_argument("--methods", default="", help="Optional comma-separated expected methods")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--allow-incomplete", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    paths = sorted(args.shard_root.glob(f"shard_*/federated_campaign/{args.result_name}"))
    if not paths:
        raise SystemExit(f"no shard results named {args.result_name} below {args.shard_root}")

    frames = [pd.read_csv(path) for path in paths]
    merged = pd.concat(frames, ignore_index=True)
    if "run_id" not in merged:
        raise SystemExit("shard results have no run_id column")
    duplicates = merged[merged["run_id"].astype(str).duplicated(keep=False)]
    if not duplicates.empty:
        ids = sorted(duplicates["run_id"].astype(str).unique())[:10]
        raise SystemExit(f"duplicate run_id values across shards: {ids}")

    matrix = pd.read_csv(args.matrix, keep_default_na=False)
    families = {item.strip() for item in args.families.split(",") if item.strip()}
    selected = matrix[matrix["experiment_family"].isin(families)]
    if args.methods:
        methods = {item.strip() for item in args.methods.split(",") if item.strip()}
        selected = selected[selected["method"].isin(methods)]
    expected = set(selected["run_id"].astype(str))
    completed = set(merged.loc[merged["status"].astype(str).eq("ok"), "run_id"].astype(str))
    missing = sorted(expected - completed)
    unexpected = sorted(set(merged["run_id"].astype(str)) - expected)
    if unexpected:
        raise SystemExit(f"unexpected run IDs in shard outputs: {unexpected[:10]}")
    if missing and not args.allow_incomplete:
        raise SystemExit(f"campaign is incomplete: {len(missing)} missing successful runs")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    merged = merged.sort_values("run_id").reset_index(drop=True)
    merged.to_csv(args.output, index=False)
    report = {
        "shard_files": [path.as_posix() for path in paths],
        "rows": int(len(merged)),
        "expected": int(len(expected)),
        "completed_ok": int(len(completed & expected)),
        "missing_count": int(len(missing)),
        "missing_run_ids": missing,
    }
    report_path = args.output.with_suffix(".merge.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[ok] merged {len(paths)} shards into {args.output}; missing={len(missing)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
