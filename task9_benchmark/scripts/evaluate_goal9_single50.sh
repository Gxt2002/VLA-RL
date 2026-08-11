#!/usr/bin/env bash
# Run one rollout on each of 50 shared Goal-9 initial states for three policies.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${TASK9_BENCHMARK_PYTHON:-${REPO_ROOT}/.venv-openpi-libero/bin/python}"
RUNS_ROOT="${TASK9_SINGLE50_RUNS_ROOT:-${REPO_ROOT}/task9_benchmark/runs/single50}"
RUN_ID="${TASK9_SINGLE50_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)-goal9-single50}"
RUN_ROOT="${RUNS_ROOT}/${RUN_ID}"
SFT_PATH="${TASK9_BENCHMARK_SFT_PATH:-${REPO_ROOT}/checkpoints/RLinf-Pi05-LIBERO-SFT}"
PPO_WEIGHTS="${TASK9_BENCHMARK_PPO_WEIGHTS:-${REPO_ROOT}/task9_ft/runs/train/20260806-090028-main/task9_ppo_pi05_h20_k5_main/checkpoints/global_step_40/actor/model_state_dict/full_weights.pt}"
CFG_PATH="${TASK9_BENCHMARK_CFG_PATH:-${REPO_ROOT}/task9_recap/runs/cfg_ft/20260808T092718Z-goal9_cfg_r1/train/checkpoints/global_step_9715/actor}"
RESET_SEED=910050
POLICY_SEED=20261001

for required_file in "${PYTHON_BIN}" "${PPO_WEIGHTS}"; do
  if [[ ! -f "${required_file}" ]]; then
    printf 'ERROR: required file does not exist: %s\n' "${required_file}" >&2
    exit 2
  fi
done
if [[ ! -d "${SFT_PATH}" || ! -d "${CFG_PATH}" ]]; then
  printf 'ERROR: SFT or CFG checkpoint directory does not exist\n' >&2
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
export TASK9_BENCHMARK_PPO_WEIGHTS="${PPO_WEIGHTS}"
export TASK9_RECAP_SFT_PATH="${SFT_PATH}"
export TASK9_RECAP_CFG_EVAL_PATH="${CFG_PATH}"

{
  printf 'schema=task9_goal9_single50_run_v1\n'
  printf 'unique_initial_states=50\n'
  printf 'rollouts_per_state_per_policy=1\n'
  printf 'primary_metric=success_once\n'
  printf 'task_id=9\nK=5\nhorizon=320\n'
  printf 'reset_seed=%s\npolicy_seed=%s\n' "${RESET_SEED}" "${POLICY_SEED}"
  printf 'sft_checkpoint=%s\n' "${SFT_PATH}"
  printf 'ppo_weights=%s\n' "${PPO_WEIGHTS}"
  printf 'cfg_checkpoint=%s\n' "${CFG_PATH}"
  printf 'host=%s\n' "$(hostname)"
} >"${RUN_ROOT}/run_manifest.txt"

run_policy() {
  local policy_name=$1
  local config_dir=$2
  local config_name=$3
  local policy_root="${RUN_ROOT}/${policy_name}"
  local repeat_dir="${policy_root}/repeat_00"
  mkdir -p "${repeat_dir}"
  export TASK9_BENCHMARK_REPEAT_DIR="${repeat_dir}"
  export TASK9_RECAP_EVAL_REPEAT_DIR="${repeat_dir}"
  printf 'RUNNING\n' >"${repeat_dir}/STATUS"
  "${PYTHON_BIN}" "${REPO_ROOT}/task9_recap/collect_goal9.py" \
    --config-path "${config_dir}" \
    --config-name "${config_name}" \
    "env.eval.total_num_envs=50" \
    "env.eval.seed=${RESET_SEED}" \
    "rollout.seed=${POLICY_SEED}" \
    2>&1 | tee "${repeat_dir}/eval.log"
  printf 'COMPLETED\n' >"${repeat_dir}/STATUS"
  "${PYTHON_BIN}" -m task9_recap.tools.validate_raw_rollouts \
    "${policy_root}" \
    --output-dir "${policy_root}/validation" \
    --expected-action-dim 7 \
    --expected-steps 320 \
    --stable-steps 25 \
    --expected-episodes 50 \
    --expected-state-repeats 1 \
    --expected-unique-states 50 \
    2>&1 | tee "${policy_root}/validation.log"
}

run_policy sft "${REPO_ROOT}/task9_recap/configs/eval" goal9_sft_baseline_eval
run_policy ppo_step40 "${REPO_ROOT}/task9_benchmark/configs/eval" goal9_ppo_formal
run_policy cfg_epoch5 "${REPO_ROOT}/task9_recap/configs/eval" goal9_cfg_positive_eval

"${PYTHON_BIN}" -m task9_benchmark.tools.analyze_single50 \
  --sft-summary "${RUN_ROOT}/sft/validation/validation_summary.json" \
  --ppo-summary "${RUN_ROOT}/ppo_step40/validation/validation_summary.json" \
  --cfg-summary "${RUN_ROOT}/cfg_epoch5/validation/validation_summary.json" \
  --output "${RUN_ROOT}/single50_results.json" \
  2>&1 | tee "${RUN_ROOT}/single50_results.log"

status=COMPLETED
printf '%s\n' "${status}" >"${STATUS_FILE}"
ln -sfn "${RUN_ROOT}" "${RUNS_ROOT}/latest"
printf 'Goal-9 Single-50 complete: %s\n' "${RUN_ROOT}"
