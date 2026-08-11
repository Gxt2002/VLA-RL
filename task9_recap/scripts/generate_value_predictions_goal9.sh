#!/usr/bin/env bash
set -euo pipefail
umask 077

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TASK_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_PATH="$(cd "${TASK_DIR}/.." && pwd)"
PYTHON_BIN="${REPO_PATH}/.venv-openpi-libero/bin/python"
ADAPTER="${TASK_DIR}/tools/generate_value_predictions.py"

usage() {
  cat <<'EOF'
Usage:
  generate_value_predictions_goal9.sh \
    --training-run task9_recap/runs/value/<run-id> \
    --prediction-set-id IMMUTABLE_SET_ID \
    [--batch-size 32] [--num-workers 2] [--device cuda:0]

The adapter requires and evaluates all five formal epoch checkpoints
(1500, 3000, 4500, 6000, 7500) on value_val only. It never starts Ray and
publishes the complete prediction set only after all five candidates pass
strict checkpoint and sidecar validation.
EOF
}

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Missing Python environment: ${PYTHON_BIN}" >&2
  exit 2
fi
if [[ ! -f "${ADAPTER}" ]]; then
  echo "Missing prediction adapter: ${ADAPTER}" >&2
  exit 2
fi
if [[ $# -eq 0 ]]; then
  usage >&2
  exit 2
fi
if [[ "$1" == "-h" || "$1" == "--help" ]]; then
  usage
  exit 0
fi

export PYTHONPATH="${REPO_PATH}:${PYTHONPATH:-}"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export MUJOCO_GL=egl

exec "${PYTHON_BIN}" "${ADAPTER}" "$@"
