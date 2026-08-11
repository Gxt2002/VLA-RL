#!/usr/bin/env bash
# Add one CFG row to the frozen historical SFT/PPO K=5 comparison.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${TASK9_BENCHMARK_PYTHON:-${REPO_ROOT}/.venv-openpi-libero/bin/python}"
RUNS_ROOT="${TASK9_CFG_LEGACY_RUNS_ROOT:-${REPO_ROOT}/task9_benchmark/runs/cfg_legacy50x2}"
RUN_ID="${TASK9_CFG_LEGACY_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)-cfg-legacy50x2}"
RUN_ROOT="${RUNS_ROOT}/${RUN_ID}"
SFT_PATH="${TASK9_BENCHMARK_SFT_PATH:-${REPO_ROOT}/checkpoints/RLinf-Pi05-LIBERO-SFT}"
CFG_PATH="${TASK9_BENCHMARK_CFG_PATH:-${REPO_ROOT}/task9_recap/runs/cfg_ft/20260808T092718Z-goal9_cfg_r1/train/checkpoints/global_step_9715/actor}"
CONFIG_DIR="${REPO_ROOT}/task9_benchmark/configs/eval"

if [[ ! -x "${PYTHON_BIN}" || ! -d "${SFT_PATH}" || ! -d "${CFG_PATH}" ]]; then
  printf 'ERROR: Python, SFT, or CFG asset is missing\n' >&2
  exit 2
fi
if [[ ! -f "${CFG_PATH}/model_state_dict/full_weights.pt" ]]; then
  printf 'ERROR: CFG full_weights.pt is missing\n' >&2
  exit 2
fi
if [[ -e "${RUN_ROOT}" || -L "${RUN_ROOT}" ]]; then
  printf 'ERROR: refusing to reuse run directory: %s\n' "${RUN_ROOT}" >&2
  exit 2
fi

mkdir -p "${RUN_ROOT}"
STATUS_FILE="${RUN_ROOT}/STATUS"
status=RUNNING
printf '%s\n' "${status}" >"${STATUS_FILE}"
finish() {
  local exit_code=$?
  if [[ "${status}" != "COMPLETED" ]]; then
    printf 'FAILED exit_code=%s\n' "${exit_code}" >"${STATUS_FILE}"
  fi
}
trap finish EXIT

export EMBODIED_PATH="${REPO_ROOT}/examples/embodiment"
export REPO_PATH="${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export ROBOT_PLATFORM="${ROBOT_PLATFORM:-LIBERO}"
export LIBERO_TYPE="${LIBERO_TYPE:-standard}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export HYDRA_FULL_ERROR=1
export TASK9_BENCHMARK_SFT_PATH="${SFT_PATH}"
export TASK9_BENCHMARK_CFG_PATH="${CFG_PATH}"

{
  printf 'schema=task9_cfg_legacy_k5_run_v1\n'
  printf 'purpose=append_CFG_row_to_frozen_task9_ft_table\n'
  printf 'frozen_sft_success_once=83/100\n'
  printf 'frozen_sft_success_at_end=67/100\n'
  printf 'frozen_ppo_step40_success_once=96/100\n'
  printf 'frozen_ppo_step40_success_at_end=85/100\n'
  printf 'task_id=9\nK=5\ndenoise_steps=5\nhorizon=320\n'
  printf 'repeats=2\ntrials_per_repeat=50\nenv_seed=0\n'
  printf 'auto_reset=true\nuse_ordered_reset_state_ids=false\n'
  printf 'cfg_checkpoint=%s\n' "${CFG_PATH}"
  printf 'sft_norm_stats=%s\n' "${SFT_PATH}"
  printf 'host=%s\n' "$(hostname)"
} >"${RUN_ROOT}/run_manifest.txt"

for repeat_index in 0 1; do
  repeat_dir="${RUN_ROOT}/repeat_$(printf '%02d' "${repeat_index}")"
  mkdir -p "${repeat_dir}"
  export TASK9_CFG_LEGACY_REPEAT_DIR="${repeat_dir}"
  printf 'RUNNING\n' >"${repeat_dir}/STATUS"
  "${PYTHON_BIN}" "${REPO_ROOT}/evaluations/eval_embodied_agent.py" \
    --config-path "${CONFIG_DIR}" \
    --config-name goal9_cfg_legacy_k5 \
    2>&1 | tee "${repeat_dir}/eval.log"
  printf 'COMPLETED\n' >"${repeat_dir}/STATUS"
  "${PYTHON_BIN}" "${REPO_ROOT}/task9_ft/summarize_metrics.py" "${repeat_dir}" \
    >"${repeat_dir}/metrics_summary.txt" 2>&1
done

"${PYTHON_BIN}" -m task9_benchmark.tools.summarize_legacy50x2 \
  "${RUN_ROOT}" \
  --output "${RUN_ROOT}/cfg_legacy50x2_results.json" \
  2>&1 | tee "${RUN_ROOT}/cfg_legacy50x2_results.log"

status=COMPLETED
printf '%s\n' "${status}" >"${STATUS_FILE}"
ln -sfn "${RUN_ROOT}" "${RUNS_ROOT}/latest"
printf 'CFG legacy 50x2 complete: %s\n' "${RUN_ROOT}"
