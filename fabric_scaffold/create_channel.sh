#!/usr/bin/env bash
set -euo pipefail

CHANNEL_NAME="${CHANNEL_NAME:-aasfed-channel}"
COMPOSE_FILE="${COMPOSE_FILE:-docker-compose-fabric.yaml}"
PROFILE="${PROFILE:-AASFedApplicationGenesis}"
BLOCK_PATH="fabric/channel-artifacts/${CHANNEL_NAME}.block"
CLI_BLOCK_PATH="/workspace/${BLOCK_PATH}"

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

cli() {
  compose exec -T cli "$@"
}

peer_cli() {
  local org_index="$1"
  shift
  local org="org${org_index}.aasfed.example.com"
  local msp="Org${org_index}MSP"
  local port
  case "$org_index" in
    1) port=7051 ;;
    2) port=8051 ;;
    3) port=9051 ;;
    *) echo "[error] unsupported org index: $org_index" >&2; exit 2 ;;
  esac
  local peer_tls_root="/workspace/fabric/crypto/peerOrganizations/${org}/peers/peer0.${org}/tls/ca.crt"
  compose exec -T \
    -e CORE_PEER_LOCALMSPID="$msp" \
    -e CORE_PEER_ADDRESS="peer0.${org}:${port}" \
    -e CORE_PEER_MSPCONFIGPATH="/workspace/fabric/crypto/peerOrganizations/${org}/users/Admin@${org}/msp" \
    -e CORE_PEER_TLS_ENABLED=true \
    -e CORE_PEER_TLS_ROOTCERT_FILE="$peer_tls_root" \
    cli "$@"
}

mkdir -p fabric/channel-artifacts
cli configtxgen \
  -configPath /workspace \
  -profile "$PROFILE" \
  -channelID "$CHANNEL_NAME" \
  -outputBlock "$CLI_BLOCK_PATH"

for admin_port in 9443 9444 9445 9446 9447; do
  cli osnadmin channel join \
    --channelID "$CHANNEL_NAME" \
    --config-block "$CLI_BLOCK_PATH" \
    -o "orderer$((admin_port - 9442)).aasfed.example.com:${admin_port}"
done

for org_index in 1 2 3; do
  peer_cli "$org_index" peer channel join -b "$CLI_BLOCK_PATH"
done

echo "[ok] Channel created and joined: ${CHANNEL_NAME}"
