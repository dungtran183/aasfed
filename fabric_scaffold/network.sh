#!/usr/bin/env bash
set -euo pipefail

CHANNEL_NAME="${CHANNEL_NAME:-aasfed-channel}"
COMPOSE_FILE="${COMPOSE_FILE:-docker-compose-fabric.yaml}"

export_docker_sock() {
  if [[ -n "${DOCKER_SOCK:-}" ]]; then
    export DOCKER_SOCK
    return
  fi
  local endpoint
  endpoint="$(docker context inspect --format '{{with index .Endpoints "docker"}}{{.Host}}{{end}}' 2>/dev/null || true)"
  if [[ "$endpoint" == unix://*".colima/"* ]]; then
    DOCKER_SOCK="/var/run/docker.sock"
  elif [[ "$endpoint" == unix://* ]]; then
    DOCKER_SOCK="${endpoint#unix://}"
  else
    DOCKER_SOCK="/var/run/docker.sock"
  fi
  export DOCKER_SOCK
}

require_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "[error] missing required command: $1" >&2
    exit 127
  fi
}

compose() {
  if docker compose version >/dev/null 2>&1; then
    docker compose -f "$COMPOSE_FILE" "$@"
  elif command -v docker-compose >/dev/null 2>&1; then
    docker-compose -f "$COMPOSE_FILE" "$@"
  else
    echo "[error] docker compose plugin or docker-compose is required" >&2
    return 127
  fi
}

case "${1:-}" in
  up)
    require_cmd docker
    export_docker_sock
    if [[ ! -d "fabric/crypto/ordererOrganizations" || ! -d "fabric/crypto/peerOrganizations" ]]; then
      if [[ -x "./bootstrap_dev_crypto.sh" ]]; then
        ./bootstrap_dev_crypto.sh
      else
        echo "[error] missing Fabric crypto material under artifacts/blockchain/fabric/crypto" >&2
        exit 2
      fi
    fi
    compose up -d
    echo "[ok] Fabric containers requested. Next: create/join ${CHANNEL_NAME} with Fabric CLI artifacts."
    ;;
  down)
    require_cmd docker
    export_docker_sock
    compose down --volumes --remove-orphans
    ;;
  check)
    require_cmd docker
    export_docker_sock
    compose ps
    ;;
  create-channel)
    require_cmd docker
    export_docker_sock
    ./create_channel.sh
    ;;
  deploy-chaincode)
    require_cmd docker
    export_docker_sock
    ./deploy_chaincode.sh
    ;;
  benchmark)
    require_cmd docker
    export_docker_sock
    python3 ../../scripts/blockchain_harness/fabric_transaction_benchmark.py \
      --compose-file "$COMPOSE_FILE" \
      --channel "$CHANNEL_NAME" \
      --chaincode "${CHAINCODE_NAME:-aasfed}" \
      --registry "${REGISTRY:-safe}" \
      --beta "${BENCHMARK_BETA:-1}" \
      --rounds "${BENCHMARK_ROUNDS:-3}" \
      --gateways "${BENCHMARK_GATEWAYS:-5}" \
      --concurrency "${BENCHMARK_CONCURRENCY:-3}" \
      --output-dir .
    ;;
  *)
    echo "Usage: $0 {up|down|check|create-channel|deploy-chaincode|benchmark}" >&2
    exit 2
    ;;
esac
