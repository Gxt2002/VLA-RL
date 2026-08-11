#!/usr/bin/env bash

set -euo pipefail

TASK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$TASK_DIR")"
VENV_DIR="${REPO_DIR}/.venv-openpi-libero"

export PYTHONPATH="${PYTHONPATH:-}"
source "${VENV_DIR}/bin/activate"

export EMBODIED_PATH="${REPO_DIR}/examples/embodiment"
export PYTHONPATH="${REPO_DIR}:${PYTHONPATH:-}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export ROBOT_PLATFORM="${ROBOT_PLATFORM:-LIBERO}"
export LIBERO_TYPE="${LIBERO_TYPE:-standard}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HYDRA_FULL_ERROR=1
export TASK9_SFT_PATH="${TASK9_SFT_PATH:-${REPO_DIR}/checkpoints/RLinf-Pi05-LIBERO-SFT}"

TARGET="${1:-baseline}"
shift || true

EVAL_STAMP="$(date +'%Y%m%d-%H%M%S')"
if [[ "${TARGET}" == "baseline" ]]; then
  LABEL=baseline
  CKPT_OVERRIDES=("runner.ckpt_path=null")
else
  if [[ ! -f "${TARGET}" ]]; then
    echo "Checkpoint does not exist: ${TARGET}" >&2
    exit 1
  fi
  LABEL=checkpoint
  CKPT_OVERRIDES=("runner.ckpt_path=${TARGET}")
fi

export TASK9_EVAL_DIR="${TASK9_EVAL_DIR:-${TASK_DIR}/runs/eval/${EVAL_STAMP}-${LABEL}}"
mkdir -p "${TASK9_EVAL_DIR}"
ln -sfn "${TASK9_EVAL_DIR}" "${TASK_DIR}/runs/eval/latest"

RUN_STATUS_FILE="${TASK9_EVAL_DIR}/STATUS"
printf "running\n" > "${RUN_STATUS_FILE}"
date --iso-8601=seconds > "${TASK9_EVAL_DIR}/started_at.txt"
{
  printf "target=%s\n" "${TARGET}"
  printf "run_dir=%s\n" "${TASK9_EVAL_DIR}"
  printf "sft_checkpoint=%s\n" "${TASK9_SFT_PATH}"
  printf "task=%s\n" "libero_goal:9"
  printf "instruction=%s\n" "put the wine bottle on the rack"
  printf "denoise_steps=%s\n" "5"
  printf "host=%s\n" "$(hostname)"
  printf "git_commit=%s\n" "$(git -C "${REPO_DIR}" rev-parse HEAD 2>/dev/null || true)"
  printf "python=%s\n" "$(python --version 2>&1)"
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null || true
  python -c "import hydra, omegaconf, ray, torch; print(f\"torch={torch.__version__} ray={ray.__version__} hydra={hydra.__version__} omegaconf={omegaconf.__version__}\")" 2>/dev/null || true
  git -C "${REPO_DIR}" status --short -- task9_ft 2>/dev/null || true
} > "${TASK9_EVAL_DIR}/run_manifest.txt"

finalize_run() {
  local exit_code=$?
  local run_status
  trap - EXIT
  set +e
  date --iso-8601=seconds > "${TASK9_EVAL_DIR}/finished_at.txt"
  if [[ ${exit_code} -eq 0 ]]; then
    run_status=completed
  elif [[ ${exit_code} -eq 130 || ${exit_code} -eq 143 ]]; then
    run_status=interrupted
  else
    run_status="failed:${exit_code}"
  fi
  printf "%s\n" "${run_status}" > "${RUN_STATUS_FILE}"
  python "${TASK_DIR}/summarize_metrics.py" "${TASK9_EVAL_DIR}" \
    > "${TASK9_EVAL_DIR}/metrics_summary.txt" 2>&1 || true
  exit "${exit_code}"
}
trap finalize_run EXIT

CMD=(
  python "${REPO_DIR}/evaluations/eval_embodied_agent.py"
  --config-path "${TASK_DIR}"
  --config-name task9_eval_pi05_k5
  "${CKPT_OVERRIDES[@]}"
  "env.eval.total_num_envs=${TOTAL_NUM_ENVS:-20}"
  "$@"
)

printf '%q ' "${CMD[@]}" | tee "${TASK9_EVAL_DIR}/command.sh"
printf '\n' | tee -a "${TASK9_EVAL_DIR}/command.sh"

"${CMD[@]}" 2>&1 | tee "${TASK9_EVAL_DIR}/eval.log"
