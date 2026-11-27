#!/usr/bin/env bash
set -euo pipefail

export COMPOSE_PROJECT_NAME=aasfed_reproduction

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
blockchain_dir="${repo_root}/artifacts/blockchain"

cd "$blockchain_dir"
./network.sh down || true
./network.sh up
./network.sh create-channel
CHAINCODE_NAME=aasfed-safe \
CHAINCODE_SRC=aasfed_safe \
CHAINCODE_LABEL=aasfed_safe_1.0 \
  ./network.sh deploy-chaincode
CHAINCODE_NAME=aasfed-naive \
CHAINCODE_SRC=aasfed_naive \
CHAINCODE_LABEL=aasfed_naive_1.0 \
  ./network.sh deploy-chaincode

cd "$repo_root"
python3 scripts/blockchain_harness/run_fabric_campaign.py \
  --phase baseline \
  --concurrency-cap 5
