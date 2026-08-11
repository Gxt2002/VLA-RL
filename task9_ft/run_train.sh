#!/usr/bin/env bash

set -euo pipefail

TASK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$TASK_DIR")"
VENV_DIR="${REPO_DIR}/.venv-openpi-libero"

if [[ ! -f "${VENV_DIR}/bin/activate" ]]; then
  echo "Missing virtual environment: ${VENV_DIR}" >&2
  exit 1
fi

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

if [[ ! -f "${TASK9_SFT_PATH}/model.safetensors" ]]; then
  echo "Missing SFT checkpoint: ${TASK9_SFT_PATH}/model.safetensors" >&2
  exit 1
fi

MODE="${1:-smoke}"
shift || true

case "${MODE}" in
  smoke)
    MODE_OVERRIDES=(
      "runner.max_steps=1"
      "runner.save_interval=1"
      "env.train.rollout_epoch=1"
      "algorithm.update_epoch=1"
      "actor.micro_batch_size=32"
      "runner.logger.experiment_name=task9_ppo_pi05_h20_k5_smoke"
    )
    ;;
  pilot)
    MODE_OVERRIDES=(
      "runner.max_steps=10"
      "runner.save_interval=5"
      "actor.micro_batch_size=32"
      "runner.logger.experiment_name=task9_ppo_pi05_h20_k5_pilot"
    )
    ;;
  main)
    MODE_OVERRIDES=(
      "runner.max_steps=50"
      "runner.save_interval=10"
      "actor.micro_batch_size=32"
      "runner.logger.experiment_name=task9_ppo_pi05_h20_k5_main"
    )
    ;;
  resume)
    if [[ -z "${RESUME_DIR:-}" ]]; then
      echo "MODE=resume requires RESUME_DIR=/absolute/path/to/global_step_N" >&2
      exit 1
    fi
    MODE_OVERRIDES=(
      "runner.resume_dir=${RESUME_DIR}"
      "runner.logger.experiment_name=task9_ppo_pi05_h20_k5_resume"
    )
    ;;
  *)
    echo "Usage: $0 {smoke|pilot|main|resume} [Hydra overrides...]" >&2
    exit 1
    ;;
esac

RUN_STAMP="$(date +'%Y%m%d-%H%M%S')"
export TASK9_RUN_DIR="${TASK9_RUN_DIR:-${TASK_DIR}/runs/train/${RUN_STAMP}-${MODE}}"
mkdir -p "${TASK9_RUN_DIR}"
ln -sfn "${TASK9_RUN_DIR}" "${TASK_DIR}/runs/train/latest"

RUN_STATUS_FILE="${TASK9_RUN_DIR}/STATUS"
printf "running\n" > "${RUN_STATUS_FILE}"
date --iso-8601=seconds > "${TASK9_RUN_DIR}/started_at.txt"
{
  printf "mode=%s\n" "${MODE}"
  printf "run_dir=%s\n" "${TASK9_RUN_DIR}"
  printf "checkpoint=%s\n" "${TASK9_SFT_PATH}"
  printf "task=%s\n" "libero_goal:9"
  printf "instruction=%s\n" "put the wine bottle on the rack"
  printf "denoise_steps=%s\n" "5"
  printf "host=%s\n" "$(hostname)"
  printf "git_commit=%s\n" "$(git -C "${REPO_DIR}" rev-parse HEAD 2>/dev/null || true)"
  printf "python=%s\n" "$(python --version 2>&1)"
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null || true
  python -c "import hydra, omegaconf, ray, torch; print(f\"torch={torch.__version__} ray={ray.__version__} hydra={hydra.__version__} omegaconf={omegaconf.__version__}\")" 2>/dev/null || true
  git -C "${REPO_DIR}" status --short -- task9_ft 2>/dev/null || true
} > "${TASK9_RUN_DIR}/run_manifest.txt"

finalize_run() {
  local exit_code=$?
  local run_status
  trap - EXIT
  set +e
  date --iso-8601=seconds > "${TASK9_RUN_DIR}/finished_at.txt"
  if [[ ${exit_code} -eq 0 ]]; then
    run_status=completed
  elif [[ ${exit_code} -eq 130 || ${exit_code} -eq 143 ]]; then
    run_status=interrupted
  else
    run_status="failed:${exit_code}"
  fi
  printf "%s\n" "${run_status}" > "${RUN_STATUS_FILE}"
  python "${TASK_DIR}/summarize_metrics.py" "${TASK9_RUN_DIR}" \
    > "${TASK9_RUN_DIR}/metrics_summary.txt" 2>&1 || true
  exit "${exit_code}"
}
trap finalize_run EXIT

CMD=(
  python "${REPO_DIR}/examples/embodiment/train_embodied_agent.py"
  --config-path "${TASK_DIR}"
  --config-name task9_ppo_pi05_h20_k5
  "${MODE_OVERRIDES[@]}"
  "$@"
)

printf '%q ' "${CMD[@]}" | tee "${TASK9_RUN_DIR}/command.sh"
printf '\n' | tee -a "${TASK9_RUN_DIR}/command.sh"

"${CMD[@]}" 2>&1 | tee "${TASK9_RUN_DIR}/train.log"
