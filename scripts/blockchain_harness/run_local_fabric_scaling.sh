#!/usr/bin/env bash
set -euo pipefail

export COMPOSE_PROJECT_NAME=aasfed_reproduction
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
blockchain_dir="${repo_root}/artifacts/blockchain"

cd "$blockchain_dir"
docker-compose -f docker-compose-fabric.yaml up -d
sleep 15

cd "$repo_root"
python3 scripts/blockchain_harness/run_fabric_campaign.py \
  --phase scaling \
  --concurrency-cap 5
