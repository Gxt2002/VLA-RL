#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_PATH="$(cd "${SCRIPT_DIR}/../.." && pwd -P)"
CONFIG_PATH="${REPO_PATH}/task9_recap/configs/value/goal9_value_overfit_smoke.yaml"
CONFIG_DIR="${REPO_PATH}/task9_recap/configs/value"
RUNS_ROOT="${REPO_PATH}/task9_recap/runs/value_smoke"
PYTHON_BIN="${REPO_PATH}/.venv-openpi-libero/bin/python"
RAY_BIN="${REPO_PATH}/.venv-openpi-libero/bin/ray"
GATE="${REPO_PATH}/task9_recap/tools/value_overfit_smoke_goal9.py"
STRICT_GATE="${REPO_PATH}/task9_recap/tools/strict_load_value_smoke_goal9.py"
CACHE_HELPER="${REPO_PATH}/task9_recap/tools/value_cache_goal9.py"
ENTRYPOINT="${REPO_PATH}/examples/recap/value/train_value.py"

DRY_RUN_MODE="${TASK9_RECAP_VALUE_SMOKE_DRY_RUN:-0}"
if [[ "${DRY_RUN_MODE}" != "0" && "${DRY_RUN_MODE}" != "1" ]]; then
  echo "TASK9_RECAP_VALUE_SMOKE_DRY_RUN must be exactly 0 or 1." >&2
  exit 2
fi

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Missing fixed Python environment: ${PYTHON_BIN}" >&2
  exit 2
fi
if [[ ! -f "${CONFIG_PATH}" || ! -f "${GATE}" || ! -f "${STRICT_GATE}" || ! -f "${CACHE_HELPER}" ]]; then
  echo "Goal-9 ValueNet overfit-smoke config/gate is incomplete." >&2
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
# The smoke is attach-only. A caller must start Ray explicitly beforehand.
export RAY_ADDRESS="${RAY_ADDRESS:-auto}"

# Preflight is intentionally before all mkdir/cp/status writes. It validates
# the isolated preset, exact local backbones, and value_train only.
PREFLIGHT_JSON="$("${PYTHON_BIN}" "${GATE}" preflight)"

RUN_ID="${TASK9_RECAP_VALUE_SMOKE_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)-goal9-value-smoke-pid$$}"
if [[ "${RUN_ID}" == */* || "${RUN_ID}" == "." || "${RUN_ID}" == ".." ]]; then
  echo "TASK9_RECAP_VALUE_SMOKE_RUN_ID must be one path component." >&2
  exit 2
fi
RUN_DIR="${RUNS_ROOT}/${RUN_ID}"
if [[ -e "${RUN_DIR}" || -L "${RUN_DIR}" ]]; then
  echo "Refusing to reuse ValueNet smoke run directory: ${RUN_DIR}" >&2
  exit 2
fi
export TASK9_RECAP_VALUE_SMOKE_RUN_DIR="${RUN_DIR}"

CHECKPOINT="${RUN_DIR}/goal9_value_overfit_smoke/checkpoints/global_step_64"
train_command=(
  "${PYTHON_BIN}"
  "${ENTRYPOINT}"
  --config-path "${CONFIG_DIR}"
  --config-name goal9_value_overfit_smoke
)
strict_load_command=(
  "${PYTHON_BIN}"
  "${STRICT_GATE}"
  --checkpoint "${CHECKPOINT}"
)
reload_command=(
  "${PYTHON_BIN}"
  "${ENTRYPOINT}"
  --config-path "${CONFIG_DIR}"
  --config-name goal9_value_overfit_smoke
  "runner.resume_dir=${CHECKPOINT}"
)

if [[ "${DRY_RUN_MODE}" == "1" ]]; then
  echo "Goal-9 ValueNet overfit-smoke preflight passed (read-only dry-run)."
  echo "TASK9_RECAP_VALUE_SMOKE_RUN_DIR=${TASK9_RECAP_VALUE_SMOKE_RUN_DIR}"
  echo "TASK9_RECAP_VALUE_CACHE_DIR=${TASK9_RECAP_VALUE_CACHE_DIR}"
  echo "TASK9_RECAP_VALUE_IPC_TMPDIR=${TASK9_RECAP_VALUE_IPC_TMPDIR}"
  printf 'Train command: '
  printf '%q ' "${train_command[@]}"
  printf '\nStrict full-weights command: '
  printf '%q ' "${strict_load_command[@]}"
  printf '\nDCP reload command: '
  printf '%q ' "${reload_command[@]}"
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

mkdir -p -- "${RUNS_ROOT}"
mkdir -- "${RUN_DIR}"
cp -- "${CONFIG_PATH}" "${RUN_DIR}/config.yaml"

ATTEMPTS_DIR="${RUN_DIR}/attempts"
mkdir -- "${ATTEMPTS_DIR}"
ATTEMPT_ID="$(date -u +%Y%m%dT%H%M%SZ)-pid$$"
ATTEMPT_DIR="${ATTEMPTS_DIR}/${ATTEMPT_ID}"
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
  printf '%q ' "${train_command[@]}"
  printf '\n'
} >"${ATTEMPT_DIR}/train_command.sh"
{
  printf '%q ' "${strict_load_command[@]}"
  printf '\n'
} >"${ATTEMPT_DIR}/strict_load_command.sh"
{
  printf '%q ' "${reload_command[@]}"
  printf '\n'
} >"${ATTEMPT_DIR}/reload_command.sh"
date -u --iso-8601=seconds >"${ATTEMPT_DIR}/started_at.txt"
printf 'running:train\n' >"${ATTEMPT_DIR}/STATUS"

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

echo "Smoke run directory: ${RUN_DIR}"
echo "Fixed subset: 4 value_train episodes x 4 explicit frames; augmentation disabled"
echo "Budget: 64 optimizer updates; checkpoint: ${CHECKPOINT}"
echo "Dataset cache: ${HF_DATASETS_CACHE}"
echo "IPC temp (small sockets only): ${TMPDIR}"
set -o pipefail
"${train_command[@]}" 2>&1 | tee "${ATTEMPT_DIR}/train.log"

# This read-only gate requires finite/nonzero gradients, finite predictions,
# decreasing train loss/MAE, at least 10% same-subset eval loss/expected-value
# MAE improvement, and a complete step-64 DCP/full checkpoint.
printf 'running:metric-and-save-gate\n' >"${ATTEMPT_DIR}/STATUS"
"${PYTHON_BIN}" "${GATE}" assess --run-dir "${RUN_DIR}" \
  >"${ATTEMPT_DIR}/assessment.json"

# A fresh CPU process checks exact tensor keys/shapes and calls strict=True.
printf 'running:fresh-full-weights-strict-load-gate\n' >"${ATTEMPT_DIR}/STATUS"
"${strict_load_command[@]}" >"${ATTEMPT_DIR}/strict_load_gate.json"

# The DCP reload process performs no optimizer update: max_steps remains 64 and
# SFTRunner starts at global_step_64. Exit 0 is therefore an isolated proof
# that model, optimizer, scheduler, and RNG state reloaded from DCP.
printf 'running:fresh-process-reload-gate\n' >"${ATTEMPT_DIR}/STATUS"
"${reload_command[@]}" 2>&1 | tee "${ATTEMPT_DIR}/reload.log"
{
  printf 'passed\n'
  printf 'checkpoint=%s\n' "${CHECKPOINT}"
  printf 'restored=model,optimizer,lr_scheduler,rng\n'
  printf 'additional_optimizer_updates=0\n'
} >"${ATTEMPT_DIR}/reload_gate.txt"

echo "Goal-9 ValueNet overfit smoke passed: strict full weights and DCP reload."
echo "Strict-load gate: ${ATTEMPT_DIR}/strict_load_gate.json"
echo "Assessment: ${ATTEMPT_DIR}/assessment.json"
