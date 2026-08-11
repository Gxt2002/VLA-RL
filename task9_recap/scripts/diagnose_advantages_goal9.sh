#!/usr/bin/env bash
set -euo pipefail
umask 077

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TASK_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_PATH="$(cd "${TASK_DIR}/.." && pwd)"
PYTHON_BIN="${REPO_PATH}/.venv-openpi-libero/bin/python"
DIAGNOSTIC_TOOL="${TASK_DIR}/tools/diagnose_advantages_goal9.py"
DATA_ROOT="${TASK_DIR}/data/goal9_sft_r1"
MANIFEST_PATH="${DATA_ROOT}/advantages_goal9_sft_r1_manifest.json"
RUN_PARENT="${TASK_DIR}/runs/advantage_diagnostics"

if [[ $# -ne 0 ]]; then
  echo "This formal launcher accepts no protocol overrides." >&2
  exit 2
fi
for required_path in "${PYTHON_BIN}" "${DIAGNOSTIC_TOOL}" "${MANIFEST_PATH}"; do
  if [[ ! -f "${required_path}" && ! -x "${required_path}" ]]; then
    echo "Missing required path: ${required_path}" >&2
    exit 2
  fi
done

RUN_ID="${TASK9_RECAP_ADVANTAGE_DIAGNOSTIC_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)-goal9-adv-diagnostic-pid$$}"
if [[ ! "${RUN_ID}" =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "Unsafe TASK9_RECAP_ADVANTAGE_DIAGNOSTIC_RUN_ID: ${RUN_ID}" >&2
  exit 2
fi
RUN_DIR="${RUN_PARENT}/${RUN_ID}"
if [[ -e "${RUN_DIR}" || -L "${RUN_DIR}" ]]; then
  echo "Refusing to reuse diagnostic run directory: ${RUN_DIR}" >&2
  exit 2
fi

export PYTHONPATH="${REPO_PATH}:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=""
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export MPLCONFIGDIR="${TASK_DIR}/cache/matplotlib"
mkdir -p -- "${RUN_PARENT}" "${MPLCONFIGDIR}"

exec "${PYTHON_BIN}" "${DIAGNOSTIC_TOOL}" \
  --dataset-root "${DATA_ROOT}" \
  --advantage-tag goal9_sft_r1 \
  --returns-tag goal9_sft_r1 \
  --manifest "${MANIFEST_PATH}" \
  --launcher-path "${SCRIPT_DIR}/diagnose_advantages_goal9.sh" \
  --run-dir "${RUN_DIR}"
