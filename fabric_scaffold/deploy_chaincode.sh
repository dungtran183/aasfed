#!/usr/bin/env bash
set -euo pipefail

CHANNEL_NAME="${CHANNEL_NAME:-aasfed-channel}"
COMPOSE_FILE="${COMPOSE_FILE:-docker-compose-fabric.yaml}"
CHAINCODE_NAME="${CHAINCODE_NAME:-aasfed}"
CHAINCODE_VERSION="${CHAINCODE_VERSION:-1.0}"
CHAINCODE_SEQUENCE="${CHAINCODE_SEQUENCE:-1}"
CHAINCODE_SRC="${CHAINCODE_SRC:-aasfed_safe}"
CHAINCODE_LABEL="${CHAINCODE_LABEL:-${CHAINCODE_NAME}_${CHAINCODE_VERSION}}"
ORDERER_ADDR="${ORDERER_ADDR:-orderer1.aasfed.example.com:7050}"
ORDERER_CA="${ORDERER_CA:-/workspace/fabric/crypto/ordererOrganizations/aasfed.example.com/orderers/orderer1.aasfed.example.com/tls/ca.crt}"
ENDORSEMENT_POLICY="${ENDORSEMENT_POLICY:-AND('Org1MSP.peer','Org2MSP.peer','Org3MSP.peer')}"
PACKAGE_PATH="/workspace/fabric/chaincode-packages/${CHAINCODE_LABEL}.tar.gz"
CHAINCODE_BUILDER_IMAGE="${CHAINCODE_BUILDER_IMAGE:-hyperledger/fabric-ccenv:2.5}"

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

peer_tls_root() {
  local org_index="$1"
  echo "/workspace/fabric/crypto/peerOrganizations/org${org_index}.aasfed.example.com/peers/peer0.org${org_index}.aasfed.example.com/tls/ca.crt"
}

mkdir -p fabric/chaincode-packages

if ! docker image inspect "$CHAINCODE_BUILDER_IMAGE" >/dev/null 2>&1; then
  docker pull "$CHAINCODE_BUILDER_IMAGE"
fi

cli peer lifecycle chaincode package "$PACKAGE_PATH" \
  --path "/workspace/chaincode/${CHAINCODE_SRC}" \
  --lang golang \
  --label "$CHAINCODE_LABEL"

for org_index in 1 2 3; do
  peer_cli "$org_index" peer lifecycle chaincode install "$PACKAGE_PATH"
done

PACKAGE_ID="$(
  peer_cli 1 peer lifecycle chaincode queryinstalled |
    sed -n "s/^Package ID: \\([^,]*\\), Label: ${CHAINCODE_LABEL}$/\\1/p" |
    head -n 1
)"
if [[ -z "$PACKAGE_ID" ]]; then
  echo "[error] package id not found for label ${CHAINCODE_LABEL}" >&2
  exit 1
fi

for org_index in 1 2 3; do
  peer_cli "$org_index" peer lifecycle chaincode approveformyorg \
    -o "$ORDERER_ADDR" \
    --tls \
    --cafile "$ORDERER_CA" \
    --channelID "$CHANNEL_NAME" \
    --name "$CHAINCODE_NAME" \
    --version "$CHAINCODE_VERSION" \
    --package-id "$PACKAGE_ID" \
    --sequence "$CHAINCODE_SEQUENCE" \
    --signature-policy "$ENDORSEMENT_POLICY"
done

peer_cli 1 peer lifecycle chaincode checkcommitreadiness \
  --channelID "$CHANNEL_NAME" \
  --name "$CHAINCODE_NAME" \
  --version "$CHAINCODE_VERSION" \
  --sequence "$CHAINCODE_SEQUENCE" \
  --signature-policy "$ENDORSEMENT_POLICY" \
  --output json

peer_cli 1 peer lifecycle chaincode commit \
  -o "$ORDERER_ADDR" \
  --tls \
  --cafile "$ORDERER_CA" \
  --channelID "$CHANNEL_NAME" \
  --name "$CHAINCODE_NAME" \
  --version "$CHAINCODE_VERSION" \
  --sequence "$CHAINCODE_SEQUENCE" \
  --signature-policy "$ENDORSEMENT_POLICY" \
  --peerAddresses peer0.org1.aasfed.example.com:7051 \
  --tlsRootCertFiles "$(peer_tls_root 1)" \
  --peerAddresses peer0.org2.aasfed.example.com:8051 \
  --tlsRootCertFiles "$(peer_tls_root 2)" \
  --peerAddresses peer0.org3.aasfed.example.com:9051 \
  --tlsRootCertFiles "$(peer_tls_root 3)"

peer_cli 1 peer lifecycle chaincode querycommitted \
  --channelID "$CHANNEL_NAME" \
  --name "$CHAINCODE_NAME"

echo "[ok] Chaincode deployed: ${CHAINCODE_NAME} (${CHAINCODE_SRC}) on ${CHANNEL_NAME}"
