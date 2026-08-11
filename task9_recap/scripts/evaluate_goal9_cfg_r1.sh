#!/usr/bin/env bash
# Formal Goal-9 evaluation: frozen SFT baseline plus both screen20-selected CFGs.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${TASK9_RECAP_PYTHON:-${REPO_ROOT}/.venv-openpi-libero/bin/python}"
MODE="${1:-pair}"
SFT_PATH="${REPO_ROOT}/checkpoints/RLinf-Pi05-LIBERO-SFT"
EVAL_CONFIG_DIR="${REPO_ROOT}/task9_recap/configs/eval"
EVAL_RUNS_ROOT="${TASK9_RECAP_EVAL_RUNS_ROOT:-${REPO_ROOT}/task9_recap/runs/cfg_eval}"
EVAL_RUN_ID="${TASK9_RECAP_EVAL_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)-goal9_cfg_eval}"
EVAL_ROOT="${EVAL_RUNS_ROOT}/${EVAL_RUN_ID}"
RESET_SEED=910050
POLICY_SEEDS=(20261001 20261002)

if [[ "${MODE}" != "baseline" && "${MODE}" != "cfg" && "${MODE}" != "pair" ]]; then
  printf 'ERROR: mode must be baseline, cfg, or pair; got %s\n' "${MODE}" >&2
  exit 2
fi
if [[ ! -x "${PYTHON_BIN}" ]]; then
  printf 'ERROR: Python is not executable: %s\n' "${PYTHON_BIN}" >&2
  exit 2
fi
if [[ -e "${EVAL_ROOT}" || -L "${EVAL_ROOT}" ]]; then
  printf 'ERROR: refusing to reuse evaluation directory: %s\n' "${EVAL_ROOT}" >&2
  exit 2
fi

mkdir -p "${EVAL_ROOT}"
STATUS_FILE="${EVAL_ROOT}/STATUS"
status="RUNNING"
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
export TASK9_RECAP_SFT_PATH="${SFT_PATH}"

"${PYTHON_BIN}" -m task9_recap.tools.preflight_cfg_ft baseline \
  --repo-root "${REPO_ROOT}" \
  --checkpoint "${SFT_PATH}" \
  --report "${EVAL_ROOT}/preflight_sft_assets.json" \
  2>&1 | tee "${EVAL_ROOT}/preflight_sft_assets.log"

SELECTION_MANIFEST=""
selected_candidates=()
if [[ "${MODE}" == "cfg" || "${MODE}" == "pair" ]]; then
  SELECTION_MANIFEST="${TASK9_RECAP_CFG_SELECTION:-}"
  if [[ -z "${SELECTION_MANIFEST}" ]]; then
    printf 'ERROR: TASK9_RECAP_CFG_SELECTION is required for CFG evaluation\n' >&2
    exit 2
  fi
  mapfile -t selected_candidates < <(
    "${PYTHON_BIN}" -c \
      'import json,sys; data=json.load(open(sys.argv[1], encoding="utf-8")); [print("{}|{}|{}".format(x["rank"], x["global_step"], x["checkpoint_dir"])) for x in data["selected"]]' \
      "${SELECTION_MANIFEST}"
  )
  if [[ "${#selected_candidates[@]}" -ne 2 ]]; then
    printf 'ERROR: selection manifest did not yield exactly two checkpoints\n' >&2
    exit 2
  fi

  "${PYTHON_BIN}" -m task9_recap.tools.select_cfg_checkpoints init-full \
    --selection "${SELECTION_MANIFEST}" \
    --output "${EVAL_ROOT}/full50_protocol.json" \
    2>&1 | tee "${EVAL_ROOT}/full50_protocol.log"

  for candidate in "${selected_candidates[@]}"; do
    IFS='|' read -r rank global_step checkpoint_path <<<"${candidate}"
    "${PYTHON_BIN}" -m task9_recap.tools.preflight_cfg_ft eval \
      --selection "${SELECTION_MANIFEST}" \
      --checkpoint "${checkpoint_path}" \
      --report "${EVAL_ROOT}/preflight_cfg_rank${rank}_step_${global_step}.json" \
      2>&1 | tee "${EVAL_ROOT}/preflight_cfg_rank${rank}_step_${global_step}.log"
  done
fi

printf 'mode=%s\nreset_seed=%s\npolicy_noise_seeds=%s,%s\n' \
  "${MODE}" "${RESET_SEED}" "${POLICY_SEEDS[0]}" "${POLICY_SEEDS[1]}" \
  >"${EVAL_ROOT}/evaluation_protocol.txt"
printf 'states=50\nhorizon=320\nstable_window=25\nK=5\ndenoise_steps=5\n' \
  >>"${EVAL_ROOT}/evaluation_protocol.txt"
printf 'selection_manifest=%s\n' "${SELECTION_MANIFEST}" \
  >>"${EVAL_ROOT}/evaluation_protocol.txt"

run_policy() {
  local policy=$1
  local config_name=$2
  local checkpoint_path=$3
  local repeat_index policy_seed repeat_dir
  local policy_root="${EVAL_ROOT}/${policy}"
  mkdir -p "${policy_root}"
  if [[ "${config_name}" == "goal9_cfg_positive_eval" ]]; then
    export TASK9_RECAP_CFG_EVAL_PATH="${checkpoint_path}"
  fi
  for repeat_index in 0 1; do
    policy_seed="${POLICY_SEEDS[${repeat_index}]}"
    repeat_dir="${policy_root}/repeat_$(printf '%02d' "${repeat_index}")"
    mkdir -p "${repeat_dir}"
    export TASK9_RECAP_EVAL_REPEAT_DIR="${repeat_dir}"
    printf 'RUNNING\n' >"${repeat_dir}/STATUS"
    "${PYTHON_BIN}" "${REPO_ROOT}/task9_recap/collect_goal9.py" \
      --config-path "${EVAL_CONFIG_DIR}" \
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

if [[ "${MODE}" == "baseline" || "${MODE}" == "pair" ]]; then
  run_policy baseline goal9_sft_baseline_eval "${SFT_PATH}"
fi
if [[ "${MODE}" == "cfg" || "${MODE}" == "pair" ]]; then
  for candidate in "${selected_candidates[@]}"; do
    IFS='|' read -r rank global_step checkpoint_path <<<"${candidate}"
    run_policy \
      "cfg_rank${rank}_step_${global_step}" \
      goal9_cfg_positive_eval \
      "${checkpoint_path}"
  done
fi

if [[ "${MODE}" == "pair" ]]; then
  "${PYTHON_BIN}" -m task9_recap.tools.select_cfg_checkpoints validate-full \
    --selection "${SELECTION_MANIFEST}" \
    --eval-root "${EVAL_ROOT}" \
    --protocol "${EVAL_ROOT}/full50_protocol.json" \
    --output "${EVAL_ROOT}/paired_validation.json" \
    2>&1 | tee "${EVAL_ROOT}/paired_validation.log"

  "${PYTHON_BIN}" -m task9_recap.tools.analyze_cfg_eval \
    --selection "${SELECTION_MANIFEST}" \
    --eval-root "${EVAL_ROOT}" \
    --protocol "${EVAL_ROOT}/full50_protocol.json" \
    --paired-validation "${EVAL_ROOT}/paired_validation.json" \
    --output "${EVAL_ROOT}/paired_analysis.json" \
    2>&1 | tee "${EVAL_ROOT}/paired_analysis.log"
fi

status="COMPLETED"
printf '%s\n' "${status}" >"${STATUS_FILE}"
printf 'Goal-9 evaluation complete: %s\n' "${EVAL_ROOT}"
