#!/usr/bin/env bash
# Apply or clear emulated wide-area conditions on the Fabric containers.
#
# The manuscript's WAN study injects one-way delay (and optional loss or
# Pareto-distributed jitter) with Linux tc/netem on the container interfaces of
# the Fabric testnet. This helper makes that step reproducible:
#
#   ./wan_netem.sh apply <one_way_delay_ms> [jitter_ms] [loss_pct]
#   ./wan_netem.sh clear
#
# Jitter, when given, uses netem's Pareto distribution. The containers need the
# NET_ADMIN capability and the iproute2 `tc` binary; a sidecar such as
# `nicolaka/netshoot` sharing each container's network namespace is used so
# the Fabric images themselves stay unmodified.
set -euo pipefail

COMPOSE_FILE="${COMPOSE_FILE:-docker-compose-fabric.yaml}"
NETSHOOT_IMAGE="${NETSHOOT_IMAGE:-nicolaka/netshoot:latest}"
IFACE="${IFACE:-eth0}"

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

containers() {
  if docker compose version >/dev/null 2>&1; then
    compose ps --format '{{.Name}}' | grep -E 'orderer|peer' || true
  else
    compose ps -q | xargs -r docker inspect --format '{{.Name}}' \
      | sed 's#^/##' | grep -E 'orderer|peer' || true
  fi
}

run_tc() {
  local container="$1"; shift
  docker run --rm --net "container:${container}" --cap-add NET_ADMIN "$NETSHOOT_IMAGE" tc "$@"
}

case "${1:-}" in
  apply)
    delay="${2:?one-way delay in ms required}"
    jitter="${3:-0}"
    loss="${4:-0}"
    for c in $(containers); do
      args=(qdisc replace dev "$IFACE" root netem delay "${delay}ms")
      if [[ "$jitter" != "0" ]]; then
        args+=("${jitter}ms" distribution pareto)
      fi
      if [[ "$loss" != "0" ]]; then
        args+=(loss "${loss}%")
      fi
      run_tc "$c" "${args[@]}"
      echo "[netem] $c: delay=${delay}ms jitter=${jitter}ms loss=${loss}%"
    done
    ;;
  clear)
    for c in $(containers); do
      run_tc "$c" qdisc del dev "$IFACE" root 2>/dev/null || true
      echo "[netem] $c: cleared"
    done
    ;;
  *)
    echo "Usage: $0 {apply <delay_ms> [jitter_ms] [loss_pct] | clear}" >&2
    exit 2
    ;;
esac
