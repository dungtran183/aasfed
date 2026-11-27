#!/bin/bash
set -euo pipefail

REPO_DIR="${1:?usage: bootstrap_venv.sh /datastore/USER/AASFED}"
if [[ "${REPO_DIR}" == *\\* ]] || [[ "${REPO_DIR}" =~ ^[A-Za-z]: ]]; then
  echo "expected a Linux/POSIX repository path, got: ${REPO_DIR}" >&2
  exit 2
fi

module clear -f
module load shared python312
python3 -m venv "${REPO_DIR}/.venv"
source "${REPO_DIR}/.venv/bin/activate"
python -m pip install --upgrade pip wheel setuptools
# The DGX driver exposes CUDA 12.8.  PyPI's default torch wheel may target a
# newer CUDA runtime, so pin the official cu128 build before installing the
# remaining project dependencies.
python -m pip install --force-reinstall 'torch==2.11.0+cu128' \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r "${REPO_DIR}/requirements.txt"
python -c 'import torch; print("torch", torch.__version__, "cuda_build", torch.version.cuda, "cuda_visible_on_login", torch.cuda.is_available())'
