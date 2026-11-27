#!/bin/bash
# Submit with, for example:
# sbatch --array=0-19%5 --export=ALL,PHASE=primary,NUM_SHARDS=20,REPO_DIR=/datastore/uitchain/AASFED,DATA_DIR=/datastore/uitchain/AASFED/data/CMAPSSData scripts/slurm/a100_campaign.sbatch
#SBATCH --job-name=aasfed-a100
#SBATCH --partition=defq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=mps:a100:2
#SBATCH --mem=64G
#SBATCH --time=72:00:00
#SBATCH --output=logs/aasfed_%A_%a.out
#SBATCH --error=logs/aasfed_%A_%a.err

set -euo pipefail

: "${REPO_DIR:?set REPO_DIR to the Linux checkout under /datastore}"
: "${DATA_DIR:?set DATA_DIR to the C-MAPSS directory under /datastore}"
ALLOWED_ROOT="/datastore/uitchain/AASFED"
PHASE="${PHASE:-primary}"
NUM_SHARDS="${NUM_SHARDS:-20}"
SHARD_INDEX="${SLURM_ARRAY_TASK_ID:-0}"
REQUIRED_VRAM="${REQUIRED_VRAM:-16384}"
USE_AMP="${USE_AMP:-0}"
LEARNING_RATE="${LEARNING_RATE:-0.02}"
LOCAL_EPOCHS="${LOCAL_EPOCHS:-5}"
OPTIMIZER="${OPTIMIZER:-adam}"
LR_SCHEDULE="${LR_SCHEDULE:-constant}"
MIN_LR_RATIO="${MIN_LR_RATIO:-0.01}"
LR_STEP_ROUND="${LR_STEP_ROUND:-10}"
LR_STEP_GAMMA="${LR_STEP_GAMMA:-0.1}"
METHODS="${METHODS:-}"
DATASETS="${DATASETS:-}"
ALPHAS="${ALPHAS:-}"
SEEDS="${SEEDS:-}"
ATTACK_MODES="${ATTACK_MODES:-}"
ATTACK_CLIENTS="${ATTACK_CLIENTS:-}"
BETAS="${BETAS:-}"
ATTACKER_SELECTION="${ATTACKER_SELECTION:-largest}"
SIGN_FLIP_FACTOR="${SIGN_FLIP_FACTOR:-1.0}"
SCALED_ATTACK_FACTOR="${SCALED_ATTACK_FACTOR:-10.0}"
VENV_DIR="${VENV_DIR:-${REPO_DIR}/.venv}"
ARTIFACT_GROUP="${ARTIFACT_GROUP:-${PHASE}}"
ARTIFACT_ROOT="${ARTIFACT_ROOT:-${REPO_DIR}/artifacts/slurm/${ARTIFACT_GROUP}/shard_${SHARD_INDEX}}"

# Hard safety boundary: this campaign must never create, overwrite, or remove
# files outside the user's dedicated AASFED tree.
require_inside_allowed_root() {
  local label="$1"
  local candidate="$2"
  local resolved
  resolved="$(realpath -m -- "${candidate}")"
  case "${resolved}" in
    "${ALLOWED_ROOT}"|"${ALLOWED_ROOT}"/*) ;;
    *) echo "${label} escapes ${ALLOWED_ROOT}: ${resolved}" >&2; exit 2 ;;
  esac
}
require_inside_allowed_root REPO_DIR "${REPO_DIR}"
require_inside_allowed_root DATA_DIR "${DATA_DIR}"
require_inside_allowed_root VENV_DIR "${VENV_DIR}"
require_inside_allowed_root ARTIFACT_ROOT "${ARTIFACT_ROOT}"

case "${PHASE}" in
  calibration|primary|byzantine|tft|ncmapss) ;;
  *) echo "PHASE must be calibration, primary, byzantine, tft, or ncmapss" >&2; exit 2 ;;
esac
if [ "${PHASE}" = "ncmapss" ]; then
  : "${NCMAPSS_FILE:?set NCMAPSS_FILE for the ncmapss phase}"
  require_inside_allowed_root NCMAPSS_FILE "${NCMAPSS_FILE}"
fi

module clear -f
module load shared python312
source "${VENV_DIR}/bin/activate"
cd "${REPO_DIR}"
mkdir -p logs "${ARTIFACT_ROOT}"

unset CUDA_VISIBLE_DEVICES
set +e
CHECK_OUT=$(/usr/local/bin/gpu_check.sh "${REQUIRED_VRAM}" "${SLURM_JOB_ID}")
EXIT_CODE=$?
set -e
if [ "${EXIT_CODE}" -eq 10 ]; then
  echo "${CHECK_OUT}"
  exit 0
elif [ "${EXIT_CODE}" -eq 11 ]; then
  echo "${CHECK_OUT}" >&2
  exit 1
fi
BEST_GPU="${CHECK_OUT}"
export CUDA_VISIBLE_DEVICES="${BEST_GPU}"
export CUDA_MPS_PIPE_DIRECTORY="${REPO_DIR}/.mps/pipe/job_${SLURM_JOB_ID}"
export CUDA_MPS_LOG_DIRECTORY="${REPO_DIR}/.mps/log/job_${SLURM_JOB_ID}"

cleanup() {
  echo quit | nvidia-cuda-mps-control >/dev/null 2>&1 || true
  rm -rf -- "${CUDA_MPS_PIPE_DIRECTORY}" "${CUDA_MPS_LOG_DIRECTORY}"
}
trap cleanup EXIT INT TERM
rm -rf -- "${CUDA_MPS_PIPE_DIRECTORY}" "${CUDA_MPS_LOG_DIRECTORY}"
mkdir -p "${CUDA_MPS_PIPE_DIRECTORY}" "${CUDA_MPS_LOG_DIRECTORY}"
nvidia-cuda-mps-control -d

PREFLIGHT_ARGS=(--repo "${REPO_DIR}" --data-dir "${DATA_DIR}")
CAMPAIGN_ARGS=(
  --phase "${PHASE}" \
  --profile paper \
  --data-dir "${DATA_DIR}" \
  --device cuda \
  --learning-rate "${LEARNING_RATE}" \
  --local-epochs "${LOCAL_EPOCHS}" \
  --optimizer "${OPTIMIZER}" \
  --lr-schedule "${LR_SCHEDULE}" \
  --min-lr-ratio "${MIN_LR_RATIO}" \
  --lr-step-round "${LR_STEP_ROUND}" \
  --lr-step-gamma "${LR_STEP_GAMMA}" \
  --attacker-selection "${ATTACKER_SELECTION}" \
  --sign-flip-factor "${SIGN_FLIP_FACTOR}" \
  --scaled-attack-factor "${SCALED_ATTACK_FACTOR}" \
  --num-shards "${NUM_SHARDS}" \
  --shard-index "${SHARD_INDEX}" \
  --artifact-root "${ARTIFACT_ROOT}"
)
if [ "${PHASE}" = "ncmapss" ]; then
  PREFLIGHT_ARGS+=(--require-ncmapss "${NCMAPSS_FILE}")
  CAMPAIGN_ARGS+=(--ncmapss-file "${NCMAPSS_FILE}")
fi
if [ "${USE_AMP}" = "1" ]; then
  CAMPAIGN_ARGS+=(--amp)
fi
if [ -n "${METHODS}" ]; then
  CAMPAIGN_ARGS+=(--methods "${METHODS}")
fi
if [ -n "${DATASETS}" ]; then
  CAMPAIGN_ARGS+=(--datasets "${DATASETS}")
fi
if [ -n "${ALPHAS}" ]; then
  CAMPAIGN_ARGS+=(--alphas "${ALPHAS}")
fi
if [ -n "${SEEDS}" ]; then
  CAMPAIGN_ARGS+=(--seeds "${SEEDS}")
fi
if [ -n "${ATTACK_MODES}" ]; then
  CAMPAIGN_ARGS+=(--attack-modes "${ATTACK_MODES}")
fi
if [ -n "${ATTACK_CLIENTS}" ]; then
  CAMPAIGN_ARGS+=(--attack-clients "${ATTACK_CLIENTS}")
fi
if [ -n "${BETAS}" ]; then
  CAMPAIGN_ARGS+=(--betas "${BETAS}")
fi
python scripts/slurm/preflight_linux.py "${PREFLIGHT_ARGS[@]}"
python scripts/run_full_campaign.py "${CAMPAIGN_ARGS[@]}"
