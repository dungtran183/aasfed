#!/usr/bin/env bash
set -euo pipefail

export COMPOSE_PROJECT_NAME=aasfed_reproduction
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
blockchain_dir="${repo_root}/artifacts/blockchain"

cd "$blockchain_dir"
cleanup() {
  ./network.sh down >/dev/null 2>&1 || true
}
trap cleanup EXIT

./network.sh down || true
./network.sh up
./network.sh create-channel
CHAINCODE_NAME=aasfed-safe \
CHAINCODE_SRC=aasfed_safe \
CHAINCODE_LABEL=aasfed_safe_sync_baselines_3.0 \
  ./network.sh deploy-chaincode

common=(
  --compose-file docker-compose-fabric.yaml
  --registry safe
  --chaincode aasfed-safe
  --rounds 5
  --gateways 10
  --concurrency 5
  --payload-bytes 33700
)

python3 "${repo_root}/scripts/blockchain_harness/fabric_transaction_benchmark.py" \
  "${common[@]}" \
  --sync-mode composite-only \
  --round-offset 10001 \
  --output-dir "${blockchain_dir}/sync_composite_only"

python3 "${repo_root}/scripts/blockchain_harness/fabric_transaction_benchmark.py" \
  "${common[@]}" \
  --sync-mode closure \
  --round-offset 11001 \
  --output-dir "${blockchain_dir}/sync_explicit_closure"
