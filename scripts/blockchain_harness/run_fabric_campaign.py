#!/usr/bin/env python3
"""Run the complete real-Fabric baseline, gateway-scale, and WAN campaigns."""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
BLOCKCHAIN = ROOT / "artifacts" / "blockchain"
HARNESS = ROOT / "scripts" / "blockchain_harness" / "fabric_transaction_benchmark.py"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=["all", "baseline", "scaling", "wan"], default="all")
    p.add_argument("--safe-chaincode", default="aasfed-safe")
    p.add_argument("--naive-chaincode", default="aasfed-naive")
    p.add_argument("--output-root", type=Path, default=BLOCKCHAIN / "campaign")
    p.add_argument("--rounds", type=int, default=50,
                   help="K=10 baseline rounds; 50 rounds gives 500 submissions")
    p.add_argument("--scaling-rounds", type=int, default=10)
    p.add_argument("--wan-rounds", type=int, default=20)
    p.add_argument(
        "--concurrency-cap",
        type=int,
        default=3,
        help="Maximum simultaneous gateway submissions per scenario",
    )
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def run(cmd: list[str], cwd: Path, dry_run: bool) -> None:
    print("+", " ".join(cmd), flush=True)
    if not dry_run:
        subprocess.run(cmd, cwd=cwd, check=True)


def benchmark(args: argparse.Namespace, label: str, registry: str, chaincode: str,
              rounds: int, gateways: int, round_offset: int) -> None:
    out = args.output_root / label
    run([
        sys.executable, str(HARNESS), "--compose-file", "docker-compose-fabric.yaml",
        "--registry", registry, "--chaincode", chaincode, "--rounds", str(rounds),
        "--round-offset", str(round_offset),
        "--gateways", str(gateways), "--concurrency", str(min(gateways, args.concurrency_cap)),
        "--payload-bytes", "33700", "--output-dir", str(out),
    ], BLOCKCHAIN, args.dry_run)


def set_netem(args: argparse.Namespace, action: str, *values: int) -> None:
    run(["bash", "wan_netem.sh", action, *(str(v) for v in values)], BLOCKCHAIN, args.dry_run)


def main() -> int:
    args = parse_args()
    if not args.dry_run:
        if platform.system() != "Linux":
            raise SystemExit("real Fabric/netem campaign must run on Linux")
        if shutil.which("docker") is None:
            raise SystemExit("docker is required")
    phases = {args.phase} if args.phase != "all" else {"baseline", "scaling", "wan"}
    args.output_root.mkdir(parents=True, exist_ok=True)

    if "baseline" in phases:
        benchmark(args, "baseline_safe_k10", "safe", args.safe_chaincode, args.rounds, 10, 1)
        benchmark(args, "baseline_naive_k10", "naive", args.naive_chaincode, args.rounds, 10, 1)

    if "scaling" in phases:
        for gateways in (5, 10, 15, 20, 25, 30, 40, 50):
            benchmark(args, f"scaling_k{gateways}", "safe", args.safe_chaincode,
                      args.scaling_rounds, gateways, 1000 + gateways * 100)

    if "wan" in phases:
        try:
            for rtt in (0, 50, 100, 200):
                one_way = rtt // 2
                set_netem(args, "clear")
                if one_way:
                    set_netem(args, "apply", one_way, 0, 0)
                benchmark(args, f"wan_rtt_{rtt}", "safe", args.safe_chaincode,
                          args.wan_rounds, 10, 10000 + rtt * 10)
            set_netem(args, "clear")
            set_netem(args, "apply", 50, 0, 2)
            benchmark(args, "wan_rtt_100_loss_2pct", "safe", args.safe_chaincode,
                      args.wan_rounds, 10, 15000)
            for jitter in (20, 50):
                set_netem(args, "clear")
                set_netem(args, "apply", 50, jitter, 0)
                benchmark(args, f"wan_rtt_100_jitter_{jitter}", "safe", args.safe_chaincode,
                          args.wan_rounds, 10, 16000 + jitter * 10)
        finally:
            set_netem(args, "clear")

    if not args.dry_run:
        summaries = []
        for path in sorted(args.output_root.glob("*/fabric_transaction_summary.csv")):
            frame = pd.read_csv(path)
            frame.insert(0, "campaign", path.parent.name)
            summaries.append(frame)
        if summaries:
            pd.concat(summaries, ignore_index=True).to_csv(args.output_root / "campaign_summary.csv", index=False)
        manifest = {
            "baseline_submissions": args.rounds * 10,
            "gateway_counts": [5, 10, 15, 20, 25, 30, 40, 50],
            "wan_rtt_ms": [0, 50, 100, 200],
            "safe_chaincode": args.safe_chaincode,
            "naive_chaincode": args.naive_chaincode,
        }
        (args.output_root / "campaign_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
