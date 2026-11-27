#!/usr/bin/env bash
set -euo pipefail

export COMPOSE_PROJECT_NAME=aasfed_reproduction
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
blockchain_dir="${repo_root}/artifacts/blockchain"

cd "$blockchain_dir"
docker-compose -f docker-compose-fabric.yaml up -d
sleep 15

python3 "${repo_root}/scripts/blockchain_harness/fabric_transaction_benchmark.py" \
  --compose-file docker-compose-fabric.yaml \
  --registry naive \
  --chaincode aasfed-naive \
  --rounds 50 \
  --round-offset 60000 \
  --gateways 10 \
  --concurrency 5 \
  --payload-bytes 33700 \
  --output-dir "${blockchain_dir}/campaign/baseline_naive_k10_retry"
