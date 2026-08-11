#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_PATH="$(cd "${SCRIPT_DIR}/../.." && pwd -P)"
CONFIG_PATH="${REPO_PATH}/task9_recap/configs/value/goal9_value_sft.yaml"
CONFIG_DIR="${REPO_PATH}/task9_recap/configs/value"
RUNS_ROOT="${REPO_PATH}/task9_recap/runs/value"
PYTHON_BIN="${REPO_PATH}/.venv-openpi-libero/bin/python"
RAY_BIN="${REPO_PATH}/.venv-openpi-libero/bin/ray"
PREFLIGHT="${REPO_PATH}/task9_recap/tools/preflight_value_goal9.py"
CACHE_HELPER="${REPO_PATH}/task9_recap/tools/value_cache_goal9.py"
ENTRYPOINT="${REPO_PATH}/examples/recap/value/train_value.py"

DRY_RUN_MODE="${TASK9_RECAP_VALUE_DRY_RUN:-0}"
RESUME_MODE="${TASK9_RECAP_VALUE_RESUME:-0}"

for value_name in DRY_RUN_MODE RESUME_MODE; do
  value="${!value_name}"
  if [[ "${value}" != "0" && "${value}" != "1" ]]; then
    echo "${value_name} must be exactly 0 or 1." >&2
    exit 2
  fi
done

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Missing fixed Python environment: ${PYTHON_BIN}" >&2
  exit 2
fi
if [[ ! -f "${CONFIG_PATH}" || ! -f "${PREFLIGHT}" || ! -f "${CACHE_HELPER}" ]]; then
  echo "Goal-9 ValueNet config/preflight is incomplete." >&2
  exit 2
fi
if [[ ! -f "${ENTRYPOINT}" ]]; then
  echo "RLinf ValueNet entrypoint is missing: ${ENTRYPOINT}" >&2
  exit 2
fi

export REPO_PATH
export PYTHONPATH="${REPO_PATH}:${PYTHONPATH:-}"
export TASK9_RECAP_VALUE_CACHE_DIR="${REPO_PATH}/task9_recap/cache"
export TASK9_RECAP_VALUE_IPC_TMPDIR="/tmp/t9v"
export HF_HOME="${TASK9_RECAP_VALUE_CACHE_DIR}/huggingface"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export TMPDIR="${TASK9_RECAP_VALUE_IPC_TMPDIR}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export HYDRA_FULL_ERROR=1
# Cluster() explicitly tries address=auto, then ray.init() on ConnectionError.
# Keeping RAY_ADDRESS set makes the fallback attach-only as well.
export RAY_ADDRESS="${RAY_ADDRESS:-auto}"

resume_args=()
resume_override=()
if [[ "${RESUME_MODE}" == "1" ]]; then
  if [[ -z "${TASK9_RECAP_VALUE_RESUME_DIR:-}" ]]; then
    echo "Resume requires TASK9_RECAP_VALUE_RESUME_DIR=.../global_step_N." >&2
    exit 2
  fi
  RESUME_DIR="$(realpath -e -- "${TASK9_RECAP_VALUE_RESUME_DIR}")"
  resume_args=(--resume-dir "${RESUME_DIR}")
  resume_override=("runner.resume_dir=${RESUME_DIR}")
else
  if [[ -n "${TASK9_RECAP_VALUE_RESUME_DIR:-}" ]]; then
    echo "TASK9_RECAP_VALUE_RESUME_DIR is set but resume mode is disabled." >&2
    exit 2
  fi
  RESUME_DIR=""
fi

# This is intentionally run before mkdir/cp/status writes. Dry-run is also
# fail-closed and does not bypass missing data or local-model identity gates.
PREFLIGHT_JSON="$("${PYTHON_BIN}" "${PREFLIGHT}" "${resume_args[@]}")"

if [[ "${RESUME_MODE}" == "1" ]]; then
  EXPERIMENT_DIR="$(dirname -- "$(dirname -- "${RESUME_DIR}")")"
  RUN_DIR="$(dirname -- "${EXPERIMENT_DIR}")"
else
  RUN_ID="${TASK9_RECAP_VALUE_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)-goal9-value-pid$$}"
  if [[ "${RUN_ID}" == */* || "${RUN_ID}" == "." || "${RUN_ID}" == ".." ]]; then
    echo "TASK9_RECAP_VALUE_RUN_ID must be one path component." >&2
    exit 2
  fi
  RUN_DIR="${RUNS_ROOT}/${RUN_ID}"
  if [[ -e "${RUN_DIR}" || -L "${RUN_DIR}" ]]; then
    echo "Refusing to reuse ValueNet run directory: ${RUN_DIR}" >&2
    exit 2
  fi
fi
export TASK9_RECAP_VALUE_RUN_DIR="${RUN_DIR}"

command=(
  "${PYTHON_BIN}"
  "${ENTRYPOINT}"
  --config-path "${CONFIG_DIR}"
  --config-name goal9_value_sft
  "${resume_override[@]}"
)

if [[ "${DRY_RUN_MODE}" == "1" ]]; then
  echo "Goal-9 ValueNet preflight passed (read-only dry-run)."
  echo "TASK9_RECAP_VALUE_RUN_DIR=${TASK9_RECAP_VALUE_RUN_DIR}"
  echo "TASK9_RECAP_VALUE_CACHE_DIR=${TASK9_RECAP_VALUE_CACHE_DIR}"
  echo "TASK9_RECAP_VALUE_IPC_TMPDIR=${TASK9_RECAP_VALUE_IPC_TMPDIR}"
  printf 'Command: '
  printf '%q ' "${command[@]}"
  printf '\n'
  exit 0
fi

if [[ ! -x "${RAY_BIN}" ]]; then
  echo "Missing Ray CLI in the fixed environment: ${RAY_BIN}" >&2
  exit 2
fi
if ! "${RAY_BIN}" status --address="${RAY_ADDRESS}" >/dev/null 2>&1; then
  echo "No existing Ray cluster is reachable at RAY_ADDRESS=${RAY_ADDRESS}." >&2
  echo "This launcher never runs 'ray start'; start Ray explicitly, then retry." >&2
  exit 2
fi

mkdir -p -- "${HF_HOME}" "${HF_DATASETS_CACHE}" "${TMPDIR}"
IPC_PROBE_JSON="$("${PYTHON_BIN}" "${CACHE_HELPER}" --repo-root "${REPO_PATH}" --probe-ipc)"

if [[ "${RESUME_MODE}" == "0" ]]; then
  mkdir -p -- "${RUNS_ROOT}"
  mkdir -- "${RUN_DIR}"
  cp -- "${CONFIG_PATH}" "${RUN_DIR}/config.yaml"
fi

ATTEMPTS_DIR="${RUN_DIR}/attempts"
mkdir -p -- "${ATTEMPTS_DIR}"
ATTEMPT_ID="$(date -u +%Y%m%dT%H%M%SZ)-pid$$"
ATTEMPT_DIR="${ATTEMPTS_DIR}/${ATTEMPT_ID}"
if [[ -e "${ATTEMPT_DIR}" || -L "${ATTEMPT_DIR}" ]]; then
  echo "Refusing to reuse attempt directory: ${ATTEMPT_DIR}" >&2
  exit 2
fi
mkdir -- "${ATTEMPT_DIR}"
printf '%s\n' "${PREFLIGHT_JSON}" >"${ATTEMPT_DIR}/preflight.json"
printf '%s\n' "${IPC_PROBE_JSON}" >"${ATTEMPT_DIR}/ipc_probe.json"
{
  printf 'TASK9_RECAP_VALUE_CACHE_DIR=%s\n' "${TASK9_RECAP_VALUE_CACHE_DIR}"
  printf 'TASK9_RECAP_VALUE_IPC_TMPDIR=%s\n' "${TASK9_RECAP_VALUE_IPC_TMPDIR}"
  printf 'HF_HOME=%s\n' "${HF_HOME}"
  printf 'HF_DATASETS_CACHE=%s\n' "${HF_DATASETS_CACHE}"
  printf 'TMPDIR=%s\n' "${TMPDIR}"
} >"${ATTEMPT_DIR}/cache_paths.txt"
{
  printf '%q ' "${command[@]}"
  printf '\n'
} >"${ATTEMPT_DIR}/command.sh"
date -u --iso-8601=seconds >"${ATTEMPT_DIR}/started_at.txt"
printf 'running\n' >"${ATTEMPT_DIR}/STATUS"

finish_attempt() {
  exit_code=$?
  date -u --iso-8601=seconds >"${ATTEMPT_DIR}/finished_at.txt"
  if [[ ${exit_code} -eq 0 ]]; then
    printf 'completed\n' >"${ATTEMPT_DIR}/STATUS"
  else
    printf 'failed:%s\n' "${exit_code}" >"${ATTEMPT_DIR}/STATUS"
  fi
  exit "${exit_code}"
}
trap finish_attempt EXIT

echo "Run directory: ${RUN_DIR}"
echo "TensorBoard: ${RUN_DIR}/tensorboard"
echo "Checkpoints: ${RUN_DIR}/goal9_value_sft/checkpoints/global_step_N"
echo "Dataset cache: ${HF_DATASETS_CACHE}"
echo "IPC temp (small sockets only): ${TMPDIR}"
set -o pipefail
"${command[@]}" 2>&1 | tee "${ATTEMPT_DIR}/train.log"
