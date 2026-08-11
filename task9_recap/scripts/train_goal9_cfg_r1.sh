#!/usr/bin/env bash
# Formal Goal-9 advantage-conditioned CFG fine-tuning launcher.
set -euo pipefail

if (( $# != 0 )); then
  printf 'ERROR: this formal launcher accepts no arguments or Hydra overrides.\n' >&2
  exit 2
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${TASK9_RECAP_PYTHON:-${REPO_ROOT}/.venv-openpi-libero/bin/python}"
DATA_ROOT="${REPO_ROOT}/task9_recap/data/goal9_sft_r1"
SFT_PATH="${REPO_ROOT}/checkpoints/RLinf-Pi05-LIBERO-SFT"
CONFIG_PATH="${REPO_ROOT}/task9_recap/configs/train/goal9_cfg_ft_r1.yaml"
CACHE_GUARD="${REPO_ROOT}/task9_recap/tools/cfg_smoke_goal9.py"
CACHE_ROOT="${REPO_ROOT}/task9_recap/cache"
OPENPI_CACHE="${CACHE_ROOT}/openpi"
HF_CACHE="${CACHE_ROOT}/huggingface"
HF_DATASETS_CACHE_DIR="${HF_CACHE}/datasets"
IPC_TMPDIR="/tmp/t9c"
RUNS_ROOT="${TASK9_RECAP_CFG_RUNS_ROOT:-${REPO_ROOT}/task9_recap/runs/cfg_ft}"
RUN_ID="${TASK9_RECAP_CFG_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)-goal9_cfg_r1}"
RUN_DIR="${RUNS_ROOT}/${RUN_ID}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  printf 'ERROR: Python is not executable: %s\n' "${PYTHON_BIN}" >&2
  exit 2
fi
if [[ ! -f "${CACHE_GUARD}" ]]; then
  printf 'ERROR: CFG cache guard is missing: %s\n' "${CACHE_GUARD}" >&2
  exit 2
fi
if [[ ! "${RUN_ID}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$ ]]; then
  printf 'ERROR: TASK9_RECAP_CFG_RUN_ID must be one safe path component.\n' >&2
  exit 2
fi
if [[ -e "${RUN_DIR}" || -L "${RUN_DIR}" ]]; then
  printf 'ERROR: refusing to reuse run directory: %s\n' "${RUN_DIR}" >&2
  exit 2
fi

mkdir -p "${RUN_DIR}"
STATUS_FILE="${RUN_DIR}/STATUS"
status="RUNNING"
printf '%s\n' "${status}" >"${STATUS_FILE}"

finish() {
  local exit_code=$?
  if [[ "${status}" != "COMPLETED" ]]; then
    printf 'FAILED exit_code=%s\n' "${exit_code}" >"${STATUS_FILE}"
  fi
}
trap finish EXIT

export REPO_PATH="${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export HYDRA_FULL_ERROR=1
export TASK9_RECAP_DATA_ROOT="${DATA_ROOT}"
export TASK9_RECAP_SFT_PATH="${SFT_PATH}"
export TASK9_RECAP_CFG_RUN_DIR="${RUN_DIR}"

export OPENPI_DATA_HOME="${OPENPI_CACHE}"
export HF_HOME="${HF_CACHE}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE_DIR}"
export TMPDIR="${IPC_TMPDIR}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

mkdir -p -- "${HF_HOME}" "${HF_DATASETS_CACHE}" "${TMPDIR}"

printf 'repo_root=%s\n' "${REPO_ROOT}" >"${RUN_DIR}/run_manifest.txt"
printf 'dataset_root=%s\n' "${DATA_ROOT}" >>"${RUN_DIR}/run_manifest.txt"
printf 'sft_checkpoint=%s\n' "${SFT_PATH}" >>"${RUN_DIR}/run_manifest.txt"
printf 'config=%s\n' "${CONFIG_PATH}" >>"${RUN_DIR}/run_manifest.txt"
printf 'global_batch_size=64\nsteps_per_epoch=1943\nepochs=5\ntotal_updates=9715\n' \
  >>"${RUN_DIR}/run_manifest.txt"
printf 'openpi_data_home=%s\nhf_home=%s\nhf_datasets_cache=%s\ntmpdir=%s\n' \
  "${OPENPI_DATA_HOME}" "${HF_HOME}" "${HF_DATASETS_CACHE}" "${TMPDIR}" \
  >>"${RUN_DIR}/run_manifest.txt"

# Fail closed on the frozen NAS tokenizer. The guard never downloads assets.
status="PREFLIGHT"
printf '%s\n' "${status}" >"${STATUS_FILE}"
"${PYTHON_BIN}" "${CACHE_GUARD}" cache \
  --repo-root "${REPO_ROOT}" \
  --report "${RUN_DIR}/preflight_cache.json" \
  2>&1 | tee "${RUN_DIR}/preflight_cache.log"

# This gate performs the expensive full-file SFT SHA256 and validates all
# 128000 advantage rows before Ray can start.
"${PYTHON_BIN}" -m task9_recap.tools.preflight_cfg_ft train \
  --repo-root "${REPO_ROOT}" \
  --dataset-root "${DATA_ROOT}" \
  --checkpoint "${SFT_PATH}" \
  --config "${CONFIG_PATH}" \
  --report "${RUN_DIR}/preflight_train.json" \
  2>&1 | tee "${RUN_DIR}/preflight_train.log"

status="RUNNING"
printf '%s\n' "${status}" >"${STATUS_FILE}"
command=(
  "${PYTHON_BIN}"
  "${REPO_ROOT}/examples/recap/cfg/train_cfg.py"
  --config-path "${REPO_ROOT}/task9_recap/configs/train"
  --config-name goal9_cfg_ft_r1
)
printf '%q ' "${command[@]}" >"${RUN_DIR}/command.sh"
printf '\n' >>"${RUN_DIR}/command.sh"

"${command[@]}" 2>&1 | tee "${RUN_DIR}/train.log"

# Training publishes identities for all five epoch checkpoints.  It performs
# no selection and reads neither training metrics nor holdout data.
"${PYTHON_BIN}" -m task9_recap.tools.preflight_cfg_ft inventory \
  --run-dir "${RUN_DIR}" \
  --output "${RUN_DIR}/checkpoint_inventory.json" \
  2>&1 | tee "${RUN_DIR}/checkpoint_inventory.log"

status="COMPLETED"
printf '%s\n' "${status}" >"${STATUS_FILE}"
printf 'CFG training complete: %s\n' "${RUN_DIR}"
printf 'Checkpoint inventory: %s\n' "${RUN_DIR}/checkpoint_inventory.json"
