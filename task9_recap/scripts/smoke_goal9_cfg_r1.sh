#!/usr/bin/env bash
# One optimizer-step Goal-9 CFG smoke. It never accepts caller Hydra overrides.
set -euo pipefail

if (( $# != 0 )); then
  printf 'ERROR: this one-step smoke accepts no arguments or Hydra overrides.\n' >&2
  exit 2
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${REPO_ROOT}/.venv-openpi-libero/bin/python"
ENTRYPOINT="${REPO_ROOT}/examples/recap/cfg/train_cfg.py"
FORMAL_CONFIG="${REPO_ROOT}/task9_recap/configs/train/goal9_cfg_ft_r1.yaml"
FORMAL_LAUNCHER="${REPO_ROOT}/task9_recap/scripts/train_goal9_cfg_r1.sh"
GUARD="${REPO_ROOT}/task9_recap/tools/cfg_smoke_goal9.py"
DATA_ROOT="${REPO_ROOT}/task9_recap/data/goal9_sft_r1"
SFT_PATH="${REPO_ROOT}/checkpoints/RLinf-Pi05-LIBERO-SFT"
CACHE_ROOT="${REPO_ROOT}/task9_recap/cache"
RUNS_ROOT="${REPO_ROOT}/task9_recap/runs/cfg_smoke"
RUN_ID="${TASK9_RECAP_CFG_SMOKE_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)-goal9-cfg-smoke-pid$$}"
RUN_DIR="${RUNS_ROOT}/${RUN_ID}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  printf 'ERROR: fixed Python is not executable: %s\n' "${PYTHON_BIN}" >&2
  exit 2
fi
if [[ ! -f "${ENTRYPOINT}" || ! -f "${FORMAL_CONFIG}" || ! -f "${GUARD}" ]]; then
  printf 'ERROR: Goal-9 CFG smoke code/config is incomplete.\n' >&2
  exit 2
fi
if [[ ! "${RUN_ID}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$ ]]; then
  printf 'ERROR: TASK9_RECAP_CFG_SMOKE_RUN_ID must be one safe path component.\n' >&2
  exit 2
fi
if [[ -L "${RUNS_ROOT}" ]]; then
  printf 'ERROR: refusing a symlinked cfg_smoke root: %s\n' "${RUNS_ROOT}" >&2
  exit 2
fi
if [[ -e "${RUN_DIR}" || -L "${RUN_DIR}" ]]; then
  printf 'ERROR: refusing to reuse CFG smoke run directory: %s\n' "${RUN_DIR}" >&2
  exit 2
fi
if ! command -v nvidia-smi >/dev/null 2>&1; then
  printf 'ERROR: nvidia-smi is required for smoke GPU memory provenance.\n' >&2
  exit 2
fi

export REPO_PATH="${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export HYDRA_FULL_ERROR=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TASK9_RECAP_DATA_ROOT="${DATA_ROOT}"
export TASK9_RECAP_SFT_PATH="${SFT_PATH}"
export TASK9_RECAP_CFG_RUN_DIR="${RUN_DIR}"
export OPENPI_DATA_HOME="${CACHE_ROOT}/openpi"
export HF_HOME="${CACHE_ROOT}/huggingface"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export TMPDIR="/tmp/t9c"
export CUDA_VISIBLE_DEVICES=0

mkdir -p -- "${HF_HOME}" "${HF_DATASETS_CACHE}" "${TMPDIR}"
mkdir -p -- "${RUNS_ROOT}"
mkdir -- "${RUN_DIR}"

STATUS_FILE="${RUN_DIR}/STATUS"
status="PREFLIGHT"
GPU_MONITOR_PID=""
printf '%s\n' "${status}" >"${STATUS_FILE}"
date -u --iso-8601=seconds >"${RUN_DIR}/started_at.txt"

stop_gpu_monitor() {
  if [[ -n "${GPU_MONITOR_PID}" ]]; then
    if kill -0 "${GPU_MONITOR_PID}" >/dev/null 2>&1; then
      kill "${GPU_MONITOR_PID}" >/dev/null 2>&1 || true
    fi
    wait "${GPU_MONITOR_PID}" >/dev/null 2>&1 || true
    GPU_MONITOR_PID=""
  fi
}

finish() {
  local exit_code=$?
  stop_gpu_monitor
  date -u --iso-8601=seconds >"${RUN_DIR}/finished_at.txt"
  if [[ "${status}" != "COMPLETED" ]]; then
    printf 'FAILED exit_code=%s\n' "${exit_code}" >"${STATUS_FILE}"
  fi
}
trap finish EXIT

printf 'repo_root=%s\n' "${REPO_ROOT}" >"${RUN_DIR}/run_manifest.txt"
printf 'formal_config=%s\noptimizer_steps=1\ncheckpoint_writes=disabled\n' \
  "${FORMAL_CONFIG}" >>"${RUN_DIR}/run_manifest.txt"
printf 'openpi_data_home=%s\nhf_home=%s\nhf_datasets_cache=%s\ntmpdir=%s\n' \
  "${OPENPI_DATA_HOME}" "${HF_HOME}" "${HF_DATASETS_CACHE}" "${TMPDIR}" \
  >>"${RUN_DIR}/run_manifest.txt"
printf 'cuda_visible_devices=%s\n' "${CUDA_VISIBLE_DEVICES}" \
  >>"${RUN_DIR}/run_manifest.txt"

# Both preflights are CPU-only and complete before nvidia-smi or training starts.
"${PYTHON_BIN}" "${GUARD}" cache \
  --repo-root "${REPO_ROOT}" \
  --report "${RUN_DIR}/preflight_cache.json" \
  2>&1 | tee "${RUN_DIR}/preflight_cache.log"

"${PYTHON_BIN}" -m task9_recap.tools.preflight_cfg_ft train \
  --repo-root "${REPO_ROOT}" \
  --dataset-root "${DATA_ROOT}" \
  --checkpoint "${SFT_PATH}" \
  --config "${FORMAL_CONFIG}" \
  --report "${RUN_DIR}/preflight_train.json" \
  2>&1 | tee "${RUN_DIR}/preflight_train.log"

command=(
  "${PYTHON_BIN}"
  "${ENTRYPOINT}"
  --config-path "${FORMAL_CONFIG%/*}"
  --config-name goal9_cfg_ft_r1
  runner.max_epochs=1
  runner.max_steps=1
  runner.save_interval=-1
  actor.global_batch_size=8
  actor.optim.lr_warmup_steps=0
  data.num_workers=1
)
printf '%q ' "${command[@]}" >"${RUN_DIR}/command.sh"
printf '\n' >>"${RUN_DIR}/command.sh"

metadata_command=(
  "${PYTHON_BIN}"
  "${GUARD}"
  metadata
  --repo-root "${REPO_ROOT}"
  --run-dir "${RUN_DIR}"
  --cache-preflight "${RUN_DIR}/preflight_cache.json"
  --formal-preflight "${RUN_DIR}/preflight_train.json"
  --launcher "${BASH_SOURCE[0]}"
  --formal-launcher "${FORMAL_LAUNCHER}"
  --command-output "${RUN_DIR}/command.json"
  --provenance-output "${RUN_DIR}/provenance.json"
)
for arg in "${command[@]}"; do
  metadata_command+=("--command-arg=${arg}")
done
"${metadata_command[@]}" >"${RUN_DIR}/metadata.log"

status="RUNNING"
printf '%s\n' "${status}" >"${STATUS_FILE}"
nvidia-smi \
  --id=0 \
  --query-gpu=index,memory.used,memory.total,utilization.gpu \
  --format=csv,noheader,nounits \
  --loop=2 \
  >"${RUN_DIR}/gpu_monitor.csv" \
  2>"${RUN_DIR}/gpu_monitor.stderr" &
GPU_MONITOR_PID=$!

"${command[@]}" 2>&1 | tee "${RUN_DIR}/train.log"

if ! kill -0 "${GPU_MONITOR_PID}" >/dev/null 2>&1; then
  printf 'ERROR: nvidia-smi monitor exited before training completed.\n' >&2
  wait "${GPU_MONITOR_PID}" >/dev/null 2>&1 || true
  GPU_MONITOR_PID=""
  exit 2
fi
stop_gpu_monitor

status="POSTCHECK"
printf '%s\n' "${status}" >"${STATUS_FILE}"
"${PYTHON_BIN}" "${GUARD}" postcheck \
  --repo-root "${REPO_ROOT}" \
  --run-dir "${RUN_DIR}" \
  --report "${RUN_DIR}/postcheck.json" \
  2>&1 | tee "${RUN_DIR}/postcheck.log"

status="COMPLETED"
printf '%s\n' "${status}" >"${STATUS_FILE}"
printf 'Goal-9 CFG one-step smoke passed: %s\n' "${RUN_DIR}"
printf 'Postcheck and peak GPU memory: %s\n' "${RUN_DIR}/postcheck.json"
