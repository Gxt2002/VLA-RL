#!/usr/bin/env bash
# Screen all five epoch checkpoints on the frozen Goal-9 20-state protocol.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${TASK9_RECAP_PYTHON:-${REPO_ROOT}/.venv-openpi-libero/bin/python}"
CFG_RUN_DIR="${TASK9_RECAP_CFG_RUN_DIR:-}"
SFT_PATH="${REPO_ROOT}/checkpoints/RLinf-Pi05-LIBERO-SFT"
CONFIG_DIR="${REPO_ROOT}/task9_recap/configs/eval"
RUNS_ROOT="${TASK9_RECAP_SCREEN_RUNS_ROOT:-${REPO_ROOT}/task9_recap/runs/cfg_screen20}"
RUN_ID="${TASK9_RECAP_SCREEN_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)-goal9_cfg_screen20}"
SCREEN_ROOT="${RUNS_ROOT}/${RUN_ID}"
RESET_SEED=910020
POLICY_SEED=20260901

if [[ -z "${CFG_RUN_DIR}" ]]; then
  printf 'ERROR: TASK9_RECAP_CFG_RUN_DIR is required\n' >&2
  exit 2
fi
if [[ ! -x "${PYTHON_BIN}" ]]; then
  printf 'ERROR: Python is not executable: %s\n' "${PYTHON_BIN}" >&2
  exit 2
fi
INVENTORY="${CFG_RUN_DIR}/checkpoint_inventory.json"
if [[ ! -f "${INVENTORY}" || -L "${INVENTORY}" ]]; then
  printf 'ERROR: checkpoint inventory is missing or unsafe: %s\n' "${INVENTORY}" >&2
  exit 2
fi
if [[ -e "${SCREEN_ROOT}" || -L "${SCREEN_ROOT}" ]]; then
  printf 'ERROR: refusing to reuse screen directory: %s\n' "${SCREEN_ROOT}" >&2
  exit 2
fi

mkdir -p "${SCREEN_ROOT}"
STATUS_FILE="${SCREEN_ROOT}/STATUS"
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
  --report "${SCREEN_ROOT}/preflight_sft_assets.json" \
  2>&1 | tee "${SCREEN_ROOT}/preflight_sft_assets.log"

# The immutable protocol is written before the first rollout.
"${PYTHON_BIN}" -m task9_recap.tools.select_cfg_checkpoints init-screen \
  --inventory "${INVENTORY}" \
  --output "${SCREEN_ROOT}/screen_protocol.json" \
  2>&1 | tee "${SCREEN_ROOT}/screen_protocol.log"

mapfile -t candidates < <(
  "${PYTHON_BIN}" -c \
    'import json,sys; data=json.load(open(sys.argv[1], encoding="utf-8")); [print("{}|{}|{}".format(x["epoch"], x["global_step"], x["checkpoint_dir"])) for x in data["checkpoints"]]' \
    "${INVENTORY}"
)
if [[ "${#candidates[@]}" -ne 5 ]]; then
  printf 'ERROR: inventory did not yield exactly five candidates\n' >&2
  exit 2
fi

for candidate in "${candidates[@]}"; do
  IFS='|' read -r epoch global_step checkpoint_path <<<"${candidate}"
  candidate_root="${SCREEN_ROOT}/epoch_$(printf '%02d' "${epoch}")_step_${global_step}"
  repeat_dir="${candidate_root}/repeat_00"
  mkdir -p "${repeat_dir}"
  printf 'RUNNING\n' >"${candidate_root}/STATUS"

  "${PYTHON_BIN}" -m task9_recap.tools.preflight_cfg_ft checkpoint \
    --inventory "${INVENTORY}" \
    --checkpoint "${checkpoint_path}" \
    --global-step "${global_step}" \
    --report "${candidate_root}/preflight_checkpoint.json" \
    2>&1 | tee "${candidate_root}/preflight_checkpoint.log"

  export TASK9_RECAP_CFG_EVAL_PATH="${checkpoint_path}"
  export TASK9_RECAP_EVAL_REPEAT_DIR="${repeat_dir}"
  printf 'RUNNING\n' >"${repeat_dir}/STATUS"
  "${PYTHON_BIN}" "${REPO_ROOT}/task9_recap/collect_goal9.py" \
    --config-path "${CONFIG_DIR}" \
    --config-name goal9_cfg_positive_screen20 \
    "env.eval.seed=${RESET_SEED}" \
    "rollout.seed=${POLICY_SEED}" \
    2>&1 | tee "${repeat_dir}/screen.log"
  printf 'COMPLETED\n' >"${repeat_dir}/STATUS"

  "${PYTHON_BIN}" -m task9_recap.tools.validate_raw_rollouts \
    "${candidate_root}" \
    --output-dir "${candidate_root}/validation" \
    --expected-action-dim 7 \
    --expected-steps 320 \
    --stable-steps 25 \
    --expected-episodes 20 \
    --expected-state-repeats 1 \
    --expected-unique-states 20 \
    2>&1 | tee "${candidate_root}/validation.log"
  printf 'COMPLETED\n' >"${candidate_root}/STATUS"
done

"${PYTHON_BIN}" -m task9_recap.tools.select_cfg_checkpoints select \
  --inventory "${INVENTORY}" \
  --screen-root "${SCREEN_ROOT}" \
  --protocol "${SCREEN_ROOT}/screen_protocol.json" \
  --output "${SCREEN_ROOT}/top2_selection.json" \
  2>&1 | tee "${SCREEN_ROOT}/selection.log"

status="COMPLETED"
printf '%s\n' "${status}" >"${STATUS_FILE}"
printf 'Screen20 complete: %s\n' "${SCREEN_ROOT}"
printf 'Top2 selection: %s\n' "${SCREEN_ROOT}/top2_selection.json"
