#!/usr/bin/env python3
"""Run real Fabric transactions against the deployed AASFed chaincode."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Sequence

import pandas as pd


ORG_ENV = {
    "CORE_PEER_LOCALMSPID": "Org1MSP",
    "CORE_PEER_ADDRESS": "peer0.org1.aasfed.example.com:7051",
    "CORE_PEER_MSPCONFIGPATH": "/workspace/fabric/crypto/peerOrganizations/org1.aasfed.example.com/users/Admin@org1.aasfed.example.com/msp",
    "CORE_PEER_TLS_ENABLED": "true",
    "CORE_PEER_TLS_ROOTCERT_FILE": "/workspace/fabric/crypto/peerOrganizations/org1.aasfed.example.com/peers/peer0.org1.aasfed.example.com/tls/ca.crt",
}

PEER_TARGETS = [
    (
        "peer0.org1.aasfed.example.com:7051",
        "/workspace/fabric/crypto/peerOrganizations/org1.aasfed.example.com/peers/peer0.org1.aasfed.example.com/tls/ca.crt",
    ),
    (
        "peer0.org2.aasfed.example.com:8051",
        "/workspace/fabric/crypto/peerOrganizations/org2.aasfed.example.com/peers/peer0.org2.aasfed.example.com/tls/ca.crt",
    ),
    (
        "peer0.org3.aasfed.example.com:9051",
        "/workspace/fabric/crypto/peerOrganizations/org3.aasfed.example.com/peers/peer0.org3.aasfed.example.com/tls/ca.crt",
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark real Fabric AASFed transactions")
    parser.add_argument("--compose-file", default="docker-compose-fabric.yaml")
    parser.add_argument("--channel", default="aasfed-channel")
    parser.add_argument("--chaincode", default="aasfed")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument(
        "--round-offset",
        type=int,
        default=1,
        help="First ledger round identifier; use disjoint offsets for repeated scenarios",
    )
    parser.add_argument("--gateways", type=int, default=5)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--payload-bytes", type=int, default=512)
    parser.add_argument(
        "--registry",
        choices=["safe", "naive"],
        default="safe",
        help="Chaincode interface: 'safe' = composite-key aasfed_safe (SubmitUpdate with 6 args); 'naive' = single-key "
        "aasfed_naive (SubmitUpdate with 4 args, TriggerAggregation(round) evaluated as a query).",
    )
    parser.add_argument(
        "--sync-mode",
        choices=["closure", "composite-only"],
        default="closure",
        help="Safe-registry synchronization: immutable round closure (production) or live composite-key range baseline.",
    )
    parser.add_argument("--beta", type=int, default=1, help="Trim parameter passed to the safe TriggerAggregation")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/blockchain"))
    parser.add_argument("--orderer", default="orderer1.aasfed.example.com:7050")
    parser.add_argument(
        "--orderer-ca",
        default="/workspace/fabric/crypto/ordererOrganizations/aasfed.example.com/orderers/orderer1.aasfed.example.com/tls/ca.crt",
    )
    return parser.parse_args()


def capture_cmd(cmd: Sequence[str]) -> str:
    proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return proc.stdout.strip()


def compose_command() -> List[str]:
    docker = shutil.which("docker")
    if docker:
        plugin = subprocess.run(
            [docker, "compose", "version"],
            text=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if plugin.returncode == 0:
            return [docker, "compose"]
    legacy = shutil.which("docker-compose")
    if legacy:
        return [legacy]
    raise RuntimeError("docker compose plugin or docker-compose is required")


COMPOSE_CMD: List[str] | None = None


def get_compose_command() -> List[str]:
    """Resolve Compose only when a real Fabric command is first executed."""
    global COMPOSE_CMD
    if COMPOSE_CMD is None:
        COMPOSE_CMD = compose_command()
    return COMPOSE_CMD


def compose_exec(compose_file: str, args: Sequence[str]) -> subprocess.CompletedProcess[str]:
    cmd = [*get_compose_command(), "-f", compose_file, "exec", "-T"]
    for key, value in ORG_ENV.items():
        cmd.extend(["-e", f"{key}={value}"])
    cmd.extend(["cli", *args])
    return subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


VALIDATION_RE = re.compile(r"status \(([A-Z_]+)\)")
HEIGHT_RE = re.compile(r'"height"\s*:\s*(\d+)')
CONFLICT_CODES = {"MVCC_READ_CONFLICT", "PHANTOM_READ_CONFLICT", "ENDORSEMENT_POLICY_FAILURE"}


def parse_validation_code(output: str, returncode: int) -> str:
    """Extract Fabric's transaction validation code from peer CLI output."""
    codes = VALIDATION_RE.findall(output or "")
    if codes:
        return codes[-1]
    return "VALID" if returncode == 0 else "CLIENT_ERROR"


def invoke_cmd(args: argparse.Namespace, ctor: str) -> List[str]:
    cmd = [
        "peer",
        "chaincode",
        "invoke",
        "-C",
        args.channel,
        "-n",
        args.chaincode,
        "-c",
        ctor,
        "-o",
        args.orderer,
        "--tls",
        "--cafile",
        args.orderer_ca,
        "--waitForEvent",
        "--waitForEventTimeout",
        "30s",
    ]
    for address, root_cert in PEER_TARGETS:
        cmd.extend(["--peerAddresses", address, "--tlsRootCertFiles", root_cert])
    return cmd


def committed_height(args: argparse.Namespace) -> int:
    """Committed ledger height of the anchored peer (peer0.org1); h* = height - 1."""
    proc = compose_exec(args.compose_file, ["peer", "channel", "getinfo", "-c", args.channel])
    match = HEIGHT_RE.search(proc.stdout or "")
    if proc.returncode != 0 or match is None:
        raise RuntimeError(f"Could not read the committed block height: {proc.stdout[-300:]}")
    return int(match.group(1))


def invoke_submit(args: argparse.Namespace, round_num: int, gateway_id: int) -> Dict[str, object]:
    payload_seed = f"{round_num}:{gateway_id}:{args.payload_bytes}".encode("utf-8")
    payload_hash = hashlib.sha256(payload_seed * max(1, args.payload_bytes // len(payload_seed))).hexdigest()
    metadata = json.dumps(
        {
            "client": f"gateway_{gateway_id:02d}",
            "bytes": args.payload_bytes,
            "source": "fabric_transaction_benchmark",
        },
        separators=(",", ":"),
    )
    gateway = f"gateway_{gateway_id:02d}"
    if args.registry == "safe":
        metadata_hash = hashlib.sha256(metadata.encode("utf-8")).hexdigest()
        timestamp = datetime.now(timezone.utc).isoformat()
        # Benchmark signature placeholder: the harness measures ledger latency, so the
        # gateway signature is a deterministic digest standing in for a real ECDSA
        # signature produced by the gateway's enrolment key.
        signature = hashlib.sha256(f"{round_num}|{gateway}|{payload_hash}|{metadata_hash}|{timestamp}".encode()).hexdigest()
        fields = ["SubmitUpdate", str(round_num), gateway, payload_hash, metadata_hash, signature, timestamp]
    else:
        fields = ["SubmitUpdate", str(round_num), gateway, payload_hash, metadata]
    ctor = json.dumps({"Args": fields}, separators=(",", ":"))
    cmd = invoke_cmd(args, ctor)
    start = time.perf_counter()
    proc = compose_exec(args.compose_file, cmd)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return {
        "mode": "fabric_real",
        "chaincode": args.chaincode,
        "registry": args.registry,
        "sync_mode": args.sync_mode if args.registry == "safe" else "naive",
        "operation": "SubmitUpdate",
        "round": round_num,
        "gateway_id": gateway_id,
        "anchor_block": "",
        "latency_ms": elapsed_ms,
        "validation_code": parse_validation_code(proc.stdout, proc.returncode),
        "status": "ok" if proc.returncode == 0 else "error",
        "returncode": proc.returncode,
        "output": proc.stdout[-600:].replace("\n", " "),
    }


def trigger_aggregation(args: argparse.Namespace, round_num: int) -> Dict[str, object]:
    anchor: object = ""
    start = time.perf_counter()
    if args.registry == "safe":
        if args.sync_mode == "closure":
            # CloseRound freezes an immutable gateway manifest. TriggerAggregation
            # subsequently reads exactly those composite keys; no historical world
            # state or unsupported block-height query is assumed.
            close_ctor = json.dumps(
                {"Args": ["CloseRound", str(round_num)]},
                separators=(",", ":"),
            )
            close_proc = compose_exec(args.compose_file, invoke_cmd(args, close_ctor))
            if close_proc.returncode != 0:
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                return {
                    "mode": "fabric_real",
                    "chaincode": args.chaincode,
                    "registry": args.registry,
                    "sync_mode": args.sync_mode,
                    "operation": "TriggerAggregation",
                    "round": round_num,
                    "gateway_id": -1,
                    "anchor_block": "round_closure_failed",
                    "latency_ms": elapsed_ms,
                    "validation_code": parse_validation_code(close_proc.stdout, close_proc.returncode),
                    "status": "error",
                    "returncode": close_proc.returncode,
                    "output": ("CloseRound: " + close_proc.stdout[-1000:]).replace("\n", " "),
                }
            anchor = "round_closure"
            aggregate_ctor = json.dumps(
                {"Args": ["TriggerAggregation", str(round_num), str(args.beta)]},
                separators=(",", ":"),
            )
            proc = compose_exec(args.compose_file, invoke_cmd(args, aggregate_ctor))
            output = "CloseRound: " + close_proc.stdout[-300:] + " TriggerAggregation: " + proc.stdout[-700:]
        else:
            anchor = "live_composite_range"
            aggregate_ctor = json.dumps(
                {"Args": ["TriggerAggregationCompositeOnly", str(round_num), str(args.beta)]},
                separators=(",", ":"),
            )
            proc = compose_exec(args.compose_file, invoke_cmd(args, aggregate_ctor))
            output = proc.stdout
    else:
        ctor = json.dumps({"Args": ["TriggerAggregation", str(round_num)]}, separators=(",", ":"))
        cmd = ["peer", "chaincode", "query", "-C", args.channel, "-n", args.chaincode, "-c", ctor]
        proc = compose_exec(args.compose_file, cmd)
        output = proc.stdout
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return {
        "mode": "fabric_real",
        "chaincode": args.chaincode,
        "registry": args.registry,
        "sync_mode": args.sync_mode if args.registry == "safe" else "naive",
        "operation": "TriggerAggregation",
        "round": round_num,
        "gateway_id": -1,
        "anchor_block": anchor,
        "latency_ms": elapsed_ms,
        "validation_code": parse_validation_code(proc.stdout, proc.returncode),
        "status": "ok" if proc.returncode == 0 else "error",
        "returncode": proc.returncode,
        "output": output[-1000:].replace("\n", " "),
    }


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    if args.rounds < 1 or args.gateways < 1 or args.round_offset < 1:
        raise ValueError("--rounds and --gateways must be positive")

    rows: List[Dict[str, object]] = []
    concurrency = max(1, min(int(args.concurrency), int(args.gateways)))
    for round_num in range(args.round_offset, args.round_offset + args.rounds):
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = {
                executor.submit(invoke_submit, args, round_num, gateway_id): gateway_id
                for gateway_id in range(args.gateways)
            }
            round_rows = []
            for future in as_completed(futures):
                row = future.result()
                round_rows.append(row)
                # MVCC/phantom conflicts are the quantity under study: record them and
                # continue. Any other failure (client, TLS, argument) aborts the run.
                if row["status"] != "ok" and row["validation_code"] not in CONFLICT_CODES:
                    rows.extend(sorted(round_rows, key=lambda item: int(item["gateway_id"])))
                    write_csv(args.output_dir / "fabric_transaction_traces.csv", rows)
                    raise RuntimeError(f"Fabric invoke failed: {row['output']}")
            rows.extend(sorted(round_rows, key=lambda item: int(item["gateway_id"])))
        aggregation_row = trigger_aggregation(args, round_num)
        rows.append(aggregation_row)
        if aggregation_row["status"] != "ok":
            write_csv(args.output_dir / "fabric_transaction_traces.csv", rows)
            raise RuntimeError(f"Fabric aggregation failed: {aggregation_row['output']}")

    trace_path = args.output_dir / "fabric_transaction_traces.csv"
    write_csv(trace_path, rows)
    df = pd.DataFrame(rows)
    df["valid"] = (df["validation_code"] == "VALID").astype(int)
    rejection = (
        df.groupby(["mode", "registry", "sync_mode", "chaincode", "operation"], as_index=False)
        .agg(attempted=("status", "size"), valid=("valid", "sum"))
    )
    rejection["rejection_rate"] = 1.0 - rejection["valid"] / rejection["attempted"]
    ok = df[df["status"] == "ok"].copy()
    latency = (
        ok.groupby(["mode", "registry", "sync_mode", "chaincode", "operation"], as_index=False)
        .agg(
            transactions=("status", "size"),
            median_latency_ms=("latency_ms", "median"),
            p95_latency_ms=("latency_ms", lambda s: float(s.quantile(0.95))),
            p99_latency_ms=("latency_ms", lambda s: float(s.quantile(0.99))),
            mean_latency_ms=("latency_ms", "mean"),
        )
    )
    summary = rejection.merge(latency, how="left", on=["mode", "registry", "sync_mode", "chaincode", "operation"]).sort_values(
        ["operation"]
    )
    summary.to_csv(args.output_dir / "fabric_transaction_summary.csv", index=False)
    manifest = {
        "mode": "fabric_real",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "channel": args.channel,
        "chaincode": args.chaincode,
        "registry": args.registry,
        "sync_mode": args.sync_mode if args.registry == "safe" else "naive",
        "beta": args.beta,
        "rounds": args.rounds,
        "round_offset": args.round_offset,
        "gateways": args.gateways,
        "concurrency": concurrency,
        "payload_bytes": args.payload_bytes,
        "trace_csv": str(trace_path),
        "summary_csv": str(args.output_dir / "fabric_transaction_summary.csv"),
        "client_mode": "docker_compose_exec_fabric_tools",
        "docker_version": capture_cmd(["docker", "--version"]),
        "docker_compose_version": capture_cmd([*get_compose_command(), "version"]),
        "fabric_tools_image": "hyperledger/fabric-tools:2.5",
    }
    (args.output_dir / "fabric_transaction_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[ok] wrote real Fabric transaction benchmark to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
