#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_PATH="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export REPO_PATH
export PYTHONPATH="${REPO_PATH}:${PYTHONPATH:-}"

PYTHON_BIN="${REPO_PATH}/.venv-openpi-libero/bin/python"
CONFIG_DIR="${REPO_PATH}/task9_recap/configs/process"
DATA_ROOT="${REPO_PATH}/task9_recap/data/goal9_sft_r1"
TAG="goal9_sft_r1"
RUN_ID="${TASK9_RECAP_RETURNS_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)-goal9_sft_r1}"
RUN_DIR="${REPO_PATH}/task9_recap/runs/returns/${RUN_ID}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Missing Python environment: ${PYTHON_BIN}" >&2
  exit 2
fi
if [[ ! -f "${DATA_ROOT}/conversion_manifest.json" ]]; then
  echo "Formal conversion is incomplete: ${DATA_ROOT}" >&2
  exit 2
fi
for split in value_train value_val holdout; do
  sidecar="${DATA_ROOT}/${split}/meta/returns_${TAG}.parquet"
  if [[ -e "${sidecar}" || -L "${sidecar}" ]]; then
    echo "Refusing to overwrite existing return sidecar: ${sidecar}" >&2
    exit 2
  fi
done
if [[ -e "${RUN_DIR}" || -L "${RUN_DIR}" ]]; then
  echo "Refusing to reuse returns run directory: ${RUN_DIR}" >&2
  exit 2
fi

mkdir -p "${RUN_DIR}"
printf 'running\n' >"${RUN_DIR}/STATUS"
date -u --iso-8601=seconds >"${RUN_DIR}/started_at.txt"
cp "${CONFIG_DIR}/compute_returns_goal9.yaml" "${RUN_DIR}/config.yaml"

finish_run() {
  exit_code=$?
  date -u --iso-8601=seconds >"${RUN_DIR}/finished_at.txt"
  if [[ ${exit_code} -eq 0 ]]; then
    printf 'completed\n' >"${RUN_DIR}/STATUS"
  else
    printf 'failed:%s\n' "${exit_code}" >"${RUN_DIR}/STATUS"
  fi
  exit "${exit_code}"
}
trap finish_run EXIT

command=(
  "${PYTHON_BIN}"
  "${REPO_PATH}/examples/recap/process/compute_returns.py"
  --config-path "${CONFIG_DIR}"
  --config-name compute_returns_goal9
)
{
  printf '%q ' "${command[@]}"
  printf '\n'
} >"${RUN_DIR}/command.sh"

set -o pipefail
"${command[@]}" 2>&1 | tee "${RUN_DIR}/compute_returns.log"

"${PYTHON_BIN}" "${REPO_PATH}/task9_recap/tools/validate_returns.py" \
  --dataset-root "${DATA_ROOT}" \
  --tag "${TAG}" \
  --output "${RUN_DIR}/validation_summary.json" \
  2>&1 | tee "${RUN_DIR}/validate_returns.log"
