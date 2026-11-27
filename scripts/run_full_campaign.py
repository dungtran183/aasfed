#!/usr/bin/env python3
"""Orchestrate every AASFed experiment group with checkpoint/resume support."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import List


ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--phase",
        choices=["all", "data-free", "smoke", "calibration", "primary", "byzantine", "tft", "ncmapss", "derive"],
        default="all",
    )
    p.add_argument("--data-dir", type=Path, default=ROOT.parent)
    p.add_argument("--ncmapss-file", type=Path, default=None)
    p.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cuda")
    p.add_argument("--amp", action="store_true")
    p.add_argument("--learning-rate", type=float, default=0.02)
    p.add_argument("--local-epochs", type=int, default=5)
    p.add_argument("--optimizer", choices=["adam", "adamw", "sgd"], default="adam")
    p.add_argument("--lr-schedule", choices=["constant", "cosine", "step"], default="constant")
    p.add_argument("--min-lr-ratio", type=float, default=0.01)
    p.add_argument("--lr-step-round", type=int, default=10)
    p.add_argument("--lr-step-gamma", type=float, default=0.1)
    p.add_argument("--central-epochs", type=int, default=100)
    p.add_argument("--methods", default="",
                   help="Optional comma-separated method filter for calibrated campaign splits")
    p.add_argument("--datasets", default="",
                   help="Optional comma-separated dataset filter passed to the runner")
    p.add_argument("--alphas", default="",
                   help="Optional comma-separated alpha filter passed to the runner")
    p.add_argument("--seeds", default="",
                   help="Optional comma-separated seed filter passed to the runner")
    p.add_argument("--attack-modes", default="")
    p.add_argument("--attack-clients", default="")
    p.add_argument("--betas", default="")
    p.add_argument("--attacker-selection", choices=["largest", "random-fixed"], default="largest")
    p.add_argument("--sign-flip-factor", type=float, default=1.0)
    p.add_argument("--scaled-attack-factor", type=float, default=10.0)
    p.add_argument("--profile", choices=["paper", "extended"], default="paper")
    p.add_argument("--artifact-root", type=Path, default=ROOT / "artifacts")
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def run(cmd: List[str], dry_run: bool) -> None:
    print("+", subprocess.list2cmdline(cmd), flush=True)
    if not dry_run:
        subprocess.run(cmd, cwd=ROOT, check=True)


def runner_common(args: argparse.Namespace, matrix: Path, output: Path) -> List[str]:
    cmd = [
        PYTHON, "scripts/run_fl_cnn_lstm.py", "--run-matrix", str(matrix),
        "--output", str(output), "--round-log-dir", str(output.parent / (output.stem + "_round_logs")),
        "--checkpoint-dir", str(output.parent / (output.stem + "_checkpoints")),
        "--data-dir", str(args.data_dir), "--rounds", "100", "--local-epochs", str(args.local_epochs),
        "--lr", str(args.learning_rate), "--optimizer", args.optimizer,
        "--lr-schedule", args.lr_schedule, "--min-lr-ratio", str(args.min_lr_ratio),
        "--lr-step-round", str(args.lr_step_round), "--lr-step-gamma", str(args.lr_step_gamma),
        "--central-epochs", str(args.central_epochs),
        "--rho", "0.3", "--bits", "8", "--beta", "1",
        "--attacker-selection", args.attacker_selection,
        "--sign-flip-factor", str(args.sign_flip_factor),
        "--scaled-attack-factor", str(args.scaled_attack_factor),
        "--participation-rate", "1.0", "--checkpoint-every", "10", "--track-round-metrics",
        "--device", args.device, "--resume", "--fail-fast",
        "--num-shards", str(args.num_shards), "--shard-index", str(args.shard_index),
    ]
    if args.amp:
        cmd.append("--amp")
    if args.methods:
        cmd += ["--methods", args.methods]
    if args.datasets:
        cmd += ["--datasets", args.datasets]
    if args.alphas:
        cmd += ["--alphas", args.alphas]
    if args.seeds:
        cmd += ["--seeds", args.seeds]
    if args.attack_modes:
        cmd += ["--attack-modes", args.attack_modes]
    if args.attack_clients:
        cmd += ["--attack-clients", args.attack_clients]
    if args.betas:
        cmd += ["--betas", args.betas]
    return cmd


def main() -> int:
    args = parse_args()
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise SystemExit("require num-shards >= 1 and 0 <= shard-index < num-shards")
    artifacts = args.artifact_root.resolve()
    paper_matrix = artifacts / "run_matrix_paper.csv"
    tft_matrix = artifacts / "run_matrix_tft.csv"
    ncmapss_matrix = artifacts / "run_matrix_ncmapss.csv"
    run([
        PYTHON, "scripts/generate_run_matrix.py", "--profile", args.profile,
        "--output", str(paper_matrix), "--summary-output", str(artifacts / "run_matrix_paper_summary.json"),
        "--tft-output", str(tft_matrix), "--ncmapss-output", str(ncmapss_matrix),
    ], args.dry_run)

    phases = {args.phase} if args.phase != "all" else {
        "data-free", "smoke", "primary", "byzantine", "tft", "ncmapss", "derive"
    }
    if "data-free" in phases:
        for script, out, extra in [
            ("clip_calibration.py", "clip_calibration.json", []),
            ("aggregator_model_study.py", "aggregator_model_study.json", ["--trials", "200", "--d", "5000"]),
            ("mask_multiround_study.py", "mask_multiround_study.json", ["--trials", "20", "--rounds", "100", "--d", "5000"]),
            ("aas_envelope_sizes.py", "aas_envelope_sizes.json", []),
        ]:
            run([PYTHON, f"scripts/analysis/{script}", *extra, "--output", str(artifacts / "analysis" / out)], args.dry_run)

    if "smoke" in phases:
        cmd = runner_common(args, paper_matrix, artifacts / "federated_campaign" / "smoke.csv")
        cmd += ["--families", "primary_federated", "--datasets", "FD001", "--alphas", "1.0",
                "--seeds", "42", "--methods", "FedAvg,AASFed", "--rounds", "2", "--local-epochs", "1",
                "--max-client-samples", "128"]
        run(cmd, args.dry_run)

    if "calibration" in phases:
        cmd = runner_common(args, paper_matrix, artifacts / "federated_campaign" / "calibration_results.csv")
        cmd += ["--families", "primary_federated", "--batch-size", "256"]
        if not args.datasets:
            cmd += ["--datasets", "FD001"]
        if not args.alphas:
            cmd += ["--alphas", "1.0"]
        if not args.seeds:
            cmd += ["--seeds", "42,43,44"]
        run(cmd, args.dry_run)

    primary_output = artifacts / "federated_campaign" / "primary_results.csv"
    if "primary" in phases:
        cmd = runner_common(args, paper_matrix, primary_output)
        cmd += ["--families", "primary_centralized,primary_federated", "--batch-size", "256"]
        run(cmd, args.dry_run)
    if "byzantine" in phases:
        cmd = runner_common(args, paper_matrix, artifacts / "federated_campaign" / "byzantine_results.csv")
        cmd += ["--families", "robustness_byzantine", "--batch-size", "256",
                "--trim-log-dir", str(artifacts / "federated_campaign" / "trim_logs")]
        run(cmd, args.dry_run)
    if "tft" in phases:
        cmd = runner_common(args, tft_matrix, artifacts / "federated_campaign" / "tft_results.csv")
        cmd += ["--backbone", "tft", "--batch-size", "64", "--grad-accum-steps", "4"]
        run(cmd, args.dry_run)
    if "ncmapss" in phases:
        if args.ncmapss_file is None:
            if args.phase == "all":
                print("[skip] N-CMAPSS: pass --ncmapss-file to enable the DS02 campaign", flush=True)
            else:
                raise SystemExit("--ncmapss-file is required for phase ncmapss")
        else:
            cmd = runner_common(args, ncmapss_matrix, artifacts / "federated_campaign" / "ncmapss_results.csv")
            cmd += ["--ncmapss-file", str(args.ncmapss_file), "--ncmapss-window-size", "50", "--batch-size", "256"]
            run(cmd, args.dry_run)
    if "derive" in phases:
        run([PYTHON, "scripts/summarize_fl_results.py", "--input", str(primary_output),
             "--output-dir", str(artifacts / "results" / "summary")], args.dry_run)
        run([PYTHON, "scripts/significance_tests.py", "--input", str(primary_output),
             "--output-dir", str(artifacts / "stats")], args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
