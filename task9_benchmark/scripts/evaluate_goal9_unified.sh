#!/usr/bin/env bash
# Evaluate SFT, PPO step-40, and CFG epoch-5 under one frozen Goal-9 protocol.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${TASK9_BENCHMARK_PYTHON:-${REPO_ROOT}/.venv-openpi-libero/bin/python}"
MODE="${1:-ppo}"
RUNS_ROOT="${TASK9_BENCHMARK_RUNS_ROOT:-${REPO_ROOT}/task9_benchmark/runs}"
RUN_ID="${TASK9_BENCHMARK_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)-goal9-unified}"
RUN_ROOT="${RUNS_ROOT}/${RUN_ID}"
PROTOCOL="${REPO_ROOT}/task9_benchmark/configs/formal50x2_protocol.json"
SFT_PATH="${TASK9_BENCHMARK_SFT_PATH:-${REPO_ROOT}/checkpoints/RLinf-Pi05-LIBERO-SFT}"
PPO_WEIGHTS="${TASK9_BENCHMARK_PPO_WEIGHTS:-${REPO_ROOT}/task9_ft/runs/train/20260806-090028-main/task9_ppo_pi05_h20_k5_main/checkpoints/global_step_40/actor/model_state_dict/full_weights.pt}"
CFG_PATH="${TASK9_BENCHMARK_CFG_PATH:-${REPO_ROOT}/task9_recap/runs/cfg_ft/20260808T092718Z-goal9_cfg_r1/train/checkpoints/global_step_9715/actor}"
REFERENCE_ROOT="${TASK9_BENCHMARK_REFERENCE_ROOT:-${REPO_ROOT}/task9_recap/runs/cfg_eval/20260810T143432Z-goal9_cfg_eval}"
REFERENCE_SFT_SUMMARY="${TASK9_BENCHMARK_SFT_SUMMARY:-${REFERENCE_ROOT}/baseline/validation/validation_summary.json}"
REFERENCE_CFG_SUMMARY="${TASK9_BENCHMARK_CFG_SUMMARY:-${REFERENCE_ROOT}/cfg_rank1_step_9715/validation/validation_summary.json}"
REFERENCE_VALIDATION="${TASK9_BENCHMARK_SOURCE_VALIDATION:-${REFERENCE_ROOT}/paired_validation.json}"
RESET_SEED=910050
POLICY_SEEDS=(20261001 20261002)

if [[ "${MODE}" != "ppo" && "${MODE}" != "all" ]]; then
  printf 'ERROR: mode must be ppo or all; got %s\n' "${MODE}" >&2
  exit 2
fi
for required_file in "${PYTHON_BIN}" "${PROTOCOL}" "${PPO_WEIGHTS}"; do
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
  printf 'ERROR: refusing to reuse benchmark directory: %s\n' "${RUN_ROOT}" >&2
  exit 2
fi
if [[ "${MODE}" == "ppo" ]]; then
  for reference_file in \
    "${REFERENCE_SFT_SUMMARY}" \
    "${REFERENCE_CFG_SUMMARY}" \
    "${REFERENCE_VALIDATION}"; do
    if [[ ! -f "${reference_file}" ]]; then
      printf 'ERROR: frozen reference evidence is missing: %s\n' "${reference_file}" >&2
      exit 2
    fi
  done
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
  printf 'schema=task9_goal9_unified_run_manifest_v1\n'
  printf 'mode=%s\n' "${MODE}"
  printf 'run_root=%s\n' "${RUN_ROOT}"
  printf 'protocol=%s\n' "${PROTOCOL}"
  printf 'sft_checkpoint=%s\n' "${SFT_PATH}"
  printf 'ppo_weights=%s\n' "${PPO_WEIGHTS}"
  printf 'cfg_checkpoint=%s\n' "${CFG_PATH}"
  printf 'reset_seed=%s\n' "${RESET_SEED}"
  printf 'policy_seeds=%s,%s\n' "${POLICY_SEEDS[0]}" "${POLICY_SEEDS[1]}"
  printf 'host=%s\n' "$(hostname)"
  printf 'git_commit=%s\n' "$(git -C "${REPO_ROOT}" rev-parse HEAD 2>/dev/null || true)"
  printf 'protocol_sha256=%s\n' "$(sha256sum "${PROTOCOL}" | cut -d ' ' -f 1)"
  printf 'ppo_weights_sha256=%s\n' "$(sha256sum "${PPO_WEIGHTS}" | cut -d ' ' -f 1)"
  printf 'cfg_weights_sha256=%s\n' "$(sha256sum "${CFG_PATH}/model_state_dict/full_weights.pt" | cut -d ' ' -f 1)"
} >"${RUN_ROOT}/run_manifest.txt"

run_policy() {
  local policy_name=$1
  local config_dir=$2
  local config_name=$3
  local policy_root="${RUN_ROOT}/${policy_name}"
  local repeat_index policy_seed repeat_dir
  mkdir -p "${policy_root}"
  for repeat_index in 0 1; do
    policy_seed="${POLICY_SEEDS[${repeat_index}]}"
    repeat_dir="${policy_root}/repeat_$(printf '%02d' "${repeat_index}")"
    mkdir -p "${repeat_dir}"
    export TASK9_BENCHMARK_REPEAT_DIR="${repeat_dir}"
    export TASK9_RECAP_EVAL_REPEAT_DIR="${repeat_dir}"
    printf 'RUNNING\n' >"${repeat_dir}/STATUS"
    "${PYTHON_BIN}" "${REPO_ROOT}/task9_recap/collect_goal9.py" \
      --config-path "${config_dir}" \
      --config-name "${config_name}" \
      "env.eval.seed=${RESET_SEED}" \
      "rollout.seed=${policy_seed}" \
      2>&1 | tee "${repeat_dir}/eval.log"
    printf 'COMPLETED\n' >"${repeat_dir}/STATUS"
  done
  "${PYTHON_BIN}" -m task9_recap.tools.validate_raw_rollouts \
    "${policy_root}" \
    --output-dir "${policy_root}/validation" \
    --expected-action-dim 7 \
    --expected-steps 320 \
    --stable-steps 25 \
    --expected-episodes 100 \
    --expected-state-repeats 2 \
    --expected-unique-states 50 \
    2>&1 | tee "${policy_root}/validation.log"
}

if [[ "${MODE}" == "all" ]]; then
  run_policy \
    sft \
    "${REPO_ROOT}/task9_recap/configs/eval" \
    goal9_sft_baseline_eval
fi
run_policy \
  ppo_step40 \
  "${REPO_ROOT}/task9_benchmark/configs/eval" \
  goal9_ppo_formal
if [[ "${MODE}" == "all" ]]; then
  run_policy \
    cfg_epoch5 \
    "${REPO_ROOT}/task9_recap/configs/eval" \
    goal9_cfg_positive_eval
fi

if [[ "${MODE}" == "all" ]]; then
  SFT_SUMMARY="${RUN_ROOT}/sft/validation/validation_summary.json"
  CFG_SUMMARY="${RUN_ROOT}/cfg_epoch5/validation/validation_summary.json"
  SOURCE_VALIDATION_ARGS=()
else
  SFT_SUMMARY="${REFERENCE_SFT_SUMMARY}"
  CFG_SUMMARY="${REFERENCE_CFG_SUMMARY}"
  SOURCE_VALIDATION_ARGS=(--source-validation "${REFERENCE_VALIDATION}")
fi

"${PYTHON_BIN}" -m task9_benchmark.tools.analyze_goal9 \
  --protocol "${PROTOCOL}" \
  --sft-summary "${SFT_SUMMARY}" \
  --ppo-summary "${RUN_ROOT}/ppo_step40/validation/validation_summary.json" \
  --cfg-summary "${CFG_SUMMARY}" \
  "${SOURCE_VALIDATION_ARGS[@]}" \
  --output "${RUN_ROOT}/paired_analysis.json" \
  2>&1 | tee "${RUN_ROOT}/paired_analysis.log"

status=COMPLETED
printf '%s\n' "${status}" >"${STATUS_FILE}"
ln -sfn "${RUN_ROOT}" "${RUNS_ROOT}/latest"
printf 'Unified Goal-9 benchmark complete: %s\n' "${RUN_ROOT}"
