#!/usr/bin/env bash
set -euo pipefail
umask 077

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TASK_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_PATH="$(cd "${TASK_DIR}/.." && pwd)"
PYTHON_BIN="${REPO_PATH}/.venv-openpi-libero/bin/python"
EVALUATOR="${TASK_DIR}/tools/evaluate_value_checkpoints.py"

usage() {
  cat <<'EOF'
Usage:
  evaluate_value_checkpoints_goal9.sh contract --checkpoint CHECKPOINT_DIR
  evaluate_value_checkpoints_goal9.sh evaluate \
    --prediction-dir PREDICTION_DIR [--prediction-dir ...] \
    --report-id IMMUTABLE_REPORT_ID

This launcher never runs model inference. The evaluate command accepts only
completed value_val prediction bundles produced under the frozen sidecar
contract, then writes one immutable report atomically.
EOF
}

[[ $# -ge 1 ]] || { usage >&2; exit 2; }
MODE="$1"
shift
case "${MODE}" in
  contract|evaluate) ;;
  -h|--help)
    usage
    exit 0
    ;;
  *)
    echo "Unknown mode: ${MODE}" >&2
    usage >&2
    exit 2
    ;;
esac

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Missing Python environment: ${PYTHON_BIN}" >&2
  exit 2
fi
if [[ ! -f "${EVALUATOR}" ]]; then
  echo "Missing evaluator: ${EVALUATOR}" >&2
  exit 2
fi

export PYTHONPATH="${REPO_PATH}:${PYTHONPATH:-}"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=""

exec "${PYTHON_BIN}" "${EVALUATOR}" "${MODE}" "$@"
