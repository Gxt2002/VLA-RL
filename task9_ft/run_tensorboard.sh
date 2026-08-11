#!/usr/bin/env bash

set -euo pipefail

TASK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "${TASK_DIR}")"
VENV_DIR="${REPO_DIR}/.venv-openpi-libero"

export PYTHONPATH="${PYTHONPATH:-}"
source "${VENV_DIR}/bin/activate"

LOG_DIR="${1:-${TASK_DIR}/runs}"
TB_HOST="${TB_HOST:-127.0.0.1}"
TB_PORT="${TB_PORT:-6006}"

if [[ ! -d "${LOG_DIR}" ]]; then
  echo "TensorBoard log directory does not exist: ${LOG_DIR}" >&2
  exit 1
fi

printf 'TensorBoard logdir: %s\n' "${LOG_DIR}"
printf 'Listening on http://%s:%s\n' "${TB_HOST}" "${TB_PORT}"
exec tensorboard \
  --logdir "${LOG_DIR}" \
  --host "${TB_HOST}" \
  --port "${TB_PORT}" \
  --reload_interval 10
