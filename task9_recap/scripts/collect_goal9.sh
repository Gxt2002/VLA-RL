#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TASK_DIR="$(dirname "${SCRIPT_DIR}")"
REPO_DIR="$(dirname "${TASK_DIR}")"
CONFIG_DIR="${TASK_DIR}/configs/collect"
VENV_DIR="${REPO_DIR}/.venv-openpi-libero"
ENTRYPOINT="${TASK_DIR}/collect_goal9.py"

if [[ ! -f "${VENV_DIR}/bin/activate" ]]; then
  echo "Missing virtual environment: ${VENV_DIR}" >&2
  exit 1
fi
if [[ ! -f "${ENTRYPOINT}" ]]; then
  echo "Missing task-local collector entrypoint: ${ENTRYPOINT}" >&2
  exit 1
fi

export PYTHONPATH="${PYTHONPATH:-}"
source "${VENV_DIR}/bin/activate"

export EMBODIED_PATH="${REPO_DIR}/examples/embodiment"
export PYTHONPATH="${REPO_DIR}:${PYTHONPATH:-}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export ROBOT_PLATFORM="${ROBOT_PLATFORM:-LIBERO}"
export LIBERO_TYPE="standard"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HYDRA_FULL_ERROR=1
export TASK9_RECAP_SFT_PATH="${TASK9_RECAP_SFT_PATH:-${REPO_DIR}/checkpoints/RLinf-Pi05-LIBERO-SFT}"

if [[ ! -f "${TASK9_RECAP_SFT_PATH}/model.safetensors" ]]; then
  echo "Missing frozen SFT checkpoint: ${TASK9_RECAP_SFT_PATH}/model.safetensors" >&2
  exit 1
fi

PROFILE="${1:-smoke}"
shift || true
RESUME_MODE="${TASK9_RECAP_RESUME:-0}"
DRY_RUN_MODE="${DRY_RUN:-0}"

if [[ "${RESUME_MODE}" != "0" && "${RESUME_MODE}" != "1" ]]; then
  echo "TASK9_RECAP_RESUME must be 0 or 1." >&2
  exit 1
fi
if [[ "${DRY_RUN_MODE}" != "0" && "${DRY_RUN_MODE}" != "1" ]]; then
  echo "DRY_RUN must be 0 or 1." >&2
  exit 1
fi

case "${PROFILE}" in
  smoke)
    NUM_ENVS=4
    REPEATS=1
    EXPECTED_EPISODES=4
    ;;
  pilot)
    NUM_ENVS=20
    REPEATS=1
    EXPECTED_EPISODES=20
    ;;
  main)
    NUM_ENVS=50
    REPEATS=8
    EXPECTED_EPISODES=400
    ;;
  *)
    echo "Usage: $0 {smoke|pilot|main} [non-critical Hydra overrides...]" >&2
    echo "  smoke: first 4 official states x 1 rollout" >&2
    echo "  pilot: first 20 official states x 1 rollout" >&2
    echo "  main:  all 50 official states x 8 independent rollouts" >&2
    exit 1
    ;;
esac

if [[ "${RESUME_MODE}" == "1" && "${PROFILE}" != "main" ]]; then
  echo "Safe resume is supported only for the main profile." >&2
  exit 1
fi

CHECKPOINT_FILE="$(realpath "${TASK9_RECAP_SFT_PATH}/model.safetensors")"
export TASK9_RECAP_SFT_PATH="$(dirname "${CHECKPOINT_FILE}")"
CHECKPOINT_SIZE_BYTES="$(stat -c '%s' "${CHECKPOINT_FILE}")"
CHECKPOINT_MTIME_EPOCH_S="$(stat -c '%Y' "${CHECKPOINT_FILE}")"

RUN_ROOT_INPUT="${TASK9_RECAP_RUN_ROOT:-${TASK_DIR}/runs/collect}"
if [[ "${RESUME_MODE}" == "1" ]]; then
  if [[ ! -d "${RUN_ROOT_INPUT}" ]]; then
    echo "Resume run root does not exist: ${RUN_ROOT_INPUT}" >&2
    exit 1
  fi
else
  mkdir -p -- "${RUN_ROOT_INPUT}"
fi
RUN_ROOT="$(realpath -- "${RUN_ROOT_INPUT}")"
RUN_STAMP="$(date -u +'%Y%m%dT%H%M%SZ')"
RUN_NAME="${RUN_STAMP}-${PROFILE}-pid$$"
if [[ "${RESUME_MODE}" == "1" ]]; then
  if [[ -z "${TASK9_RECAP_COLLECT_DIR:-}" ]]; then
    echo "Resume requires TASK9_RECAP_COLLECT_DIR to name the failed main run." >&2
    exit 1
  fi
  if [[ ! -d "${TASK9_RECAP_COLLECT_DIR}" ]]; then
    echo "Resume directory does not exist: ${TASK9_RECAP_COLLECT_DIR}" >&2
    exit 1
  fi
  RUN_DIR="$(realpath -- "${TASK9_RECAP_COLLECT_DIR}")"
  if [[ "${RUN_DIR}" != "${RUN_ROOT}/"* ]]; then
    echo "Resume directory must be a child of ${RUN_ROOT}: ${RUN_DIR}" >&2
    exit 1
  fi
else
  RUN_DIR_INPUT="${TASK9_RECAP_COLLECT_DIR:-${RUN_ROOT}/${RUN_NAME}}"
  RUN_DIR="$(realpath -m -- "${RUN_DIR_INPUT}")"
  if [[ "${RUN_DIR}" != "${RUN_ROOT}/"* ]]; then
    echo "Collection directory must be a child of ${RUN_ROOT}: ${RUN_DIR}" >&2
    exit 1
  fi
  if [[ -e "${RUN_DIR}" || -L "${RUN_DIR}" ]]; then
    echo "Refusing to reuse an existing collection directory: ${RUN_DIR}" >&2
    exit 1
  fi
  mkdir -p -- "$(dirname -- "${RUN_DIR}")"
  mkdir -- "${RUN_DIR}"
  mkdir -- "${RUN_DIR}/repeats"
fi

STATUS_FILE="${RUN_DIR}/STATUS"
ATTEMPT_STARTED=0
READ_ONLY_RESUME_DRY_RUN=0
if [[ "${RESUME_MODE}" == "1" && "${DRY_RUN_MODE}" == "1" ]]; then
  READ_ONLY_RESUME_DRY_RUN=1
fi
if [[ "${RESUME_MODE}" == "1" ]]; then
  for required_file in \
    "${STATUS_FILE}" \
    "${RUN_DIR}/run_manifest.txt" \
    "${RUN_DIR}/finished_at.txt"; do
    if [[ -L "${required_file}" ]]; then
      echo "Refusing resume symlink for required file: ${required_file}" >&2
      exit 1
    fi
    if [[ ! -f "${required_file}" ]]; then
      echo "Resume directory is missing required file: ${required_file}" >&2
      exit 1
    fi
  done
  if [[ -L "${RUN_DIR}/repeats" ]]; then
    echo "Refusing resume symlink for repeats directory: ${RUN_DIR}/repeats" >&2
    exit 1
  fi
  if [[ ! -d "${RUN_DIR}/repeats" ]]; then
    echo "Resume directory is missing repeats directory: ${RUN_DIR}/repeats" >&2
    exit 1
  fi
  for guarded_path in \
    "${RUN_DIR}/resume_history" \
    "${RUN_DIR}/failed_attempts" \
    "${RUN_DIR}/validation" \
    "${RUN_DIR}/validation.log"; do
    if [[ -L "${guarded_path}" ]]; then
      echo "Refusing resume symlink for mutable path: ${guarded_path}" >&2
      exit 1
    fi
  done
  PREVIOUS_RUN_STATUS="$(<"${STATUS_FILE}")"
  case "${PREVIOUS_RUN_STATUS}" in
    failed:* | interrupted) ;;
    *)
      echo "Refusing to resume run with status '${PREVIOUS_RUN_STATUS}'." >&2
      exit 1
      ;;
  esac
else
  printf 'running\n' > "${STATUS_FILE}"
  date --iso-8601=seconds > "${RUN_DIR}/started_at.txt"
  ATTEMPT_STARTED=1
fi

CHECKPOINT_HASH_TMP=""
finalize_status() {
  local exit_code=$?
  local current_size
  local current_mtime
  local current_sha256
  trap - EXIT

  if [[ "${ATTEMPT_STARTED}" != "1" ]]; then
    exit "${exit_code}"
  fi

  if [[ -n "${CHECKPOINT_HASH_TMP}" && -f "${CHECKPOINT_HASH_TMP}" ]]; then
    rm -f "${CHECKPOINT_HASH_TMP}"
  fi

  if [[ "${DRY_RUN_MODE}" != "1" ]]; then
    current_size="$(stat -c '%s' "${CHECKPOINT_FILE}" 2>/dev/null || printf 'missing')"
    current_mtime="$(stat -c '%Y' "${CHECKPOINT_FILE}" 2>/dev/null || printf 'missing')"
    current_sha256="${CHECKPOINT_SHA256:-missing}"
    if [[ "${RESUME_MODE}" == "1" ]]; then
      current_sha256="$(
        sha256sum "${CHECKPOINT_FILE}" 2>/dev/null |
          awk '{print $1}' || true
      )"
    fi
    if [[ "${current_size}" != "${CHECKPOINT_SIZE_BYTES}" ||
          "${current_mtime}" != "${CHECKPOINT_MTIME_EPOCH_S}" ||
          ( "${RESUME_MODE}" == "1" && "${current_sha256}" != "${CHECKPOINT_SHA256}" ) ]]; then
      printf 'failed:checkpoint_changed\n' > "${STATUS_FILE}"
      echo "Frozen checkpoint identity changed during collection." >&2
      if [[ ${exit_code} -eq 0 ]]; then
        exit_code=86
      fi
    fi
  fi

  date --iso-8601=seconds > "${RUN_DIR}/finished_at.txt"
  if [[ "$(<"${STATUS_FILE}")" == 'running' ]]; then
    if [[ ${exit_code} -eq 130 || ${exit_code} -eq 143 ]]; then
      printf 'interrupted\n' > "${STATUS_FILE}"
    else
      printf 'failed:%s\n' "${exit_code}" > "${STATUS_FILE}"
    fi
  fi
  exit "${exit_code}"
}
trap finalize_status EXIT

# Lossless pickle observations retain the per-step success signal. A 400-episode
# run is roughly 50 GiB before filesystem/pickle overhead.
if [[ "${PROFILE}" == "main" && "${SKIP_SPACE_CHECK:-0}" != "1" ]]; then
  AVAILABLE_KIB="$(df -Pk "${RUN_ROOT}" | awk 'NR==2 {print $4}')"
  REQUIRED_KIB=$((60 * 1024 * 1024))
  if [[ -z "${AVAILABLE_KIB}" || "${AVAILABLE_KIB}" -lt "${REQUIRED_KIB}" ]]; then
    echo "Main collection requires at least 60 GiB free under ${RUN_ROOT}." >&2
    echo "Set SKIP_SPACE_CHECK=1 only after verifying storage manually." >&2
    if [[ "${RESUME_MODE}" != "1" ]]; then
      printf 'failed:insufficient_space\n' > "${STATUS_FILE}"
    fi
    exit 1
  fi
fi

CHECKPOINT_CACHE_DIR="${TASK_DIR}/artifacts/checkpoint_identity"
CHECKPOINT_IDENTITY_KEY="$(
  printf '%s\0%s\0%s\n' "${CHECKPOINT_FILE}" "${CHECKPOINT_SIZE_BYTES}" "${CHECKPOINT_MTIME_EPOCH_S}" |
    sha256sum |
    awk '{print $1}'
)"
if [[ "${RESUME_MODE}" == "1" ]]; then
  CHECKPOINT_CACHE_FILE="not_used_resume_full_sha"
  CHECKPOINT_SHA256="$(
    sha256sum "${CHECKPOINT_FILE}" |
      awk '{print $1}'
  )"
  if [[ ! "${CHECKPOINT_SHA256}" =~ ^[0-9a-f]{64}$ ]]; then
    echo "Failed to compute checkpoint SHA256: ${CHECKPOINT_FILE}" >&2
    exit 1
  fi
elif [[ "${DRY_RUN_MODE}" == "1" ]]; then
  CHECKPOINT_SHA256="not_computed_dry_run"
  CHECKPOINT_CACHE_FILE="not_used_dry_run"
else
  mkdir -p "${CHECKPOINT_CACHE_DIR}"
  CHECKPOINT_CACHE_FILE="${CHECKPOINT_CACHE_DIR}/${CHECKPOINT_IDENTITY_KEY}.sha256"
  CHECKPOINT_SHA256=""
  if [[ -r "${CHECKPOINT_CACHE_FILE}" ]]; then
    IFS= read -r CHECKPOINT_SHA256 < "${CHECKPOINT_CACHE_FILE}" || true
  fi
  if [[ ! "${CHECKPOINT_SHA256}" =~ ^[0-9a-f]{64}$ ]]; then
    CHECKPOINT_HASH_TMP="${CHECKPOINT_CACHE_FILE}.tmp.${BASHPID}"
    sha256sum "${CHECKPOINT_FILE}" |
      awk '{print $1}' > "${CHECKPOINT_HASH_TMP}"
    IFS= read -r CHECKPOINT_SHA256 < "${CHECKPOINT_HASH_TMP}"
    if [[ ! "${CHECKPOINT_SHA256}" =~ ^[0-9a-f]{64}$ ]]; then
      echo "Failed to compute checkpoint SHA256: ${CHECKPOINT_FILE}" >&2
      exit 1
    fi
    mv "${CHECKPOINT_HASH_TMP}" "${CHECKPOINT_CACHE_FILE}"
    CHECKPOINT_HASH_TMP=""
  fi
fi

BASE_SEED="${TASK9_RECAP_BASE_SEED:-20260807}"
if [[ "${RESUME_MODE}" == "1" ]]; then
  validate_manifest_keys() {
    local manifest_path="$1"
    local duplicate_key
    duplicate_key="$(
      awk -F= '
        index($0, "=") == 0 { next }
        {
          key = $1
          if (key == "") { print "<empty>"; exit }
          if (++seen[key] > 1) { print key; exit }
        }
      ' "${manifest_path}"
    )"
    if [[ -n "${duplicate_key}" ]]; then
      echo "Resume manifest has duplicate/invalid key '${duplicate_key}': ${manifest_path}" >&2
      exit 1
    fi
  }
  validate_manifest_keys "${RUN_DIR}/run_manifest.txt"
  manifest_value() {
    local key="$1"
    awk -F= -v key="${key}" '$1 == key {sub(/^[^=]*=/, ""); print; exit}' \
      "${RUN_DIR}/run_manifest.txt"
  }
  require_manifest_value() {
    local key="$1"
    local expected="$2"
    local actual
    actual="$(manifest_value "${key}")"
    if [[ "${actual}" != "${expected}" ]]; then
      echo "Resume manifest mismatch for ${key}: expected '${expected}', got '${actual}'." >&2
      exit 1
    fi
  }

  require_manifest_value profile main
  require_manifest_value run_dir "${RUN_DIR}"
  require_manifest_value checkpoint_model_file "${CHECKPOINT_FILE}"
  require_manifest_value checkpoint_size_bytes "${CHECKPOINT_SIZE_BYTES}"
  require_manifest_value checkpoint_mtime_epoch_s "${CHECKPOINT_MTIME_EPOCH_S}"
  require_manifest_value checkpoint_sha256 "${CHECKPOINT_SHA256}"
  require_manifest_value collector_policy RLinf-Pi05-LIBERO-SFT
  require_manifest_value task libero_goal:9
  require_manifest_value official_states "${NUM_ENVS}"
  require_manifest_value repeats "${REPEATS}"
  require_manifest_value expected_episodes "${EXPECTED_EPISODES}"
  require_manifest_value action_chunk 5
  require_manifest_value episode_horizon 320
  require_manifest_value stable_window_low_level_steps 25
  require_manifest_value noise_method flow_sde
  require_manifest_value noise_level 0.3
  require_manifest_value denoise_steps 5
  require_manifest_value env_seed 0
  require_manifest_value rollout_base_seed "${BASE_SEED}"

  if [[ "${READ_ONLY_RESUME_DRY_RUN}" != "1" ]]; then
    RESUME_HISTORY_DIR="${RUN_DIR}/resume_history"
    mkdir -p "${RESUME_HISTORY_DIR}"
    RESUME_RECORD="${RESUME_HISTORY_DIR}/${RUN_STAMP}-pid$$.txt"
    {
      printf 'resumed_at=%s\n' "$(date --iso-8601=seconds)"
      printf 'previous_status=%s\n' "${PREVIOUS_RUN_STATUS}"
      printf 'previous_finished_at=%s\n' "$(<"${RUN_DIR}/finished_at.txt")"
      printf 'checkpoint_sha256=%s\n' "${CHECKPOINT_SHA256}"
    } > "${RESUME_RECORD}"
    ATTEMPT_STARTED=1
    printf 'running\n' > "${STATUS_FILE}"
    rm -f "${RUN_DIR}/finished_at.txt"
  fi
else
{
  printf 'profile=%s\n' "${PROFILE}"
  printf 'run_dir=%s\n' "${RUN_DIR}"
  printf 'checkpoint=%s\n' "${TASK9_RECAP_SFT_PATH}"
  printf 'checkpoint_model_file=%s\n' "${CHECKPOINT_FILE}"
  printf 'checkpoint_size_bytes=%s\n' "${CHECKPOINT_SIZE_BYTES}"
  printf 'checkpoint_mtime_epoch_s=%s\n' "${CHECKPOINT_MTIME_EPOCH_S}"
  printf 'checkpoint_sha256=%s\n' "${CHECKPOINT_SHA256}"
  printf 'checkpoint_identity_cache=%s\n' "${CHECKPOINT_CACHE_FILE}"
  printf 'collector_policy=%s\n' 'RLinf-Pi05-LIBERO-SFT'
  printf 'task=%s\n' 'libero_goal:9'
  printf 'instruction=%s\n' 'put the wine bottle on the rack'
  printf 'official_states=%s\n' "${NUM_ENVS}"
  printf 'repeats=%s\n' "${REPEATS}"
  printf 'expected_episodes=%s\n' "${EXPECTED_EPISODES}"
  printf 'action_chunk=%s\n' '5'
  printf 'episode_horizon=%s\n' '320'
  printf 'stable_window_low_level_steps=%s\n' '25'
  printf 'noise_method=%s\n' 'flow_sde'
  printf 'noise_level=%s\n' '0.3'
  printf 'denoise_steps=%s\n' '5'
  printf 'env_seed=%s\n' '0'
  printf 'rollout_base_seed=%s\n' "${BASE_SEED}"
  printf 'host=%s\n' "$(hostname)"
  printf 'git_commit=%s\n' "$(git -C "${REPO_DIR}" rev-parse HEAD 2>/dev/null || true)"
  printf 'python=%s\n' "$(python --version 2>&1)"
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null || true
} > "${RUN_DIR}/run_manifest.txt"

git -C "${REPO_DIR}" status --short -- task9_recap task9_ft task3_ft > "${RUN_DIR}/git_status.txt" 2>&1 || true
fi

for ((repeat_id = 0; repeat_id < REPEATS; repeat_id++)); do
  printf -v REPEAT_NAME 'repeat_%02d' "${repeat_id}"
  REPEAT_DIR="${RUN_DIR}/repeats/${REPEAT_NAME}"
  REPEAT_RAW_DIR="${REPEAT_DIR}/dataset/raw"
  REPEAT_SEED=$((BASE_SEED + repeat_id))

  if [[ "${RESUME_MODE}" == "1" && -L "${REPEAT_DIR}" ]]; then
    echo "Refusing resume symlink for repeat directory: ${REPEAT_DIR}" >&2
    exit 1
  fi
  if [[ "${RESUME_MODE}" == "1" && -d "${REPEAT_DIR}" ]]; then
    if [[ -L "${REPEAT_DIR}/STATUS" ]]; then
      echo "Refusing resume symlink for repeat STATUS: ${REPEAT_DIR}/STATUS" >&2
      exit 1
    fi
    if [[ ! -f "${REPEAT_DIR}/STATUS" ]]; then
      echo "Refusing to resume ${REPEAT_NAME} without a STATUS file." >&2
      exit 1
    fi
    REPEAT_STATUS="$(<"${REPEAT_DIR}/STATUS")"
    if [[ -L "${REPEAT_DIR}/dataset" ]]; then
      echo "Refusing resume symlink for repeat dataset: ${REPEAT_DIR}/dataset" >&2
      exit 1
    fi
    if [[ -L "${REPEAT_RAW_DIR}" ]]; then
      echo "Refusing resume symlink for repeat raw directory: ${REPEAT_RAW_DIR}" >&2
      exit 1
    fi
    if [[ -d "${REPEAT_RAW_DIR}" ]]; then
      REPEAT_PICKLES="$(find "${REPEAT_RAW_DIR}" -type f -name '*.pkl' -printf '.' | wc -c | awk '{print $1}')"
    else
      REPEAT_PICKLES=0
    fi
    if [[ "${REPEAT_STATUS}" == "completed" ]]; then
      if [[ -L "${REPEAT_DIR}/repeat_manifest.txt" ]]; then
        echo "Refusing resume symlink for repeat manifest: ${REPEAT_DIR}/repeat_manifest.txt" >&2
        exit 1
      fi
      if [[ ! -f "${REPEAT_DIR}/repeat_manifest.txt" ]]; then
        echo "Completed ${REPEAT_NAME} is missing repeat_manifest.txt." >&2
        exit 1
      fi
      validate_manifest_keys "${REPEAT_DIR}/repeat_manifest.txt"
      if [[ "${REPEAT_PICKLES}" -ne "${NUM_ENVS}" ||
            "$(awk -F= '$1 == "repeat_id" {print $2}' "${REPEAT_DIR}/repeat_manifest.txt")" != "${repeat_id}" ||
            "$(awk -F= '$1 == "rollout_seed" {print $2}' "${REPEAT_DIR}/repeat_manifest.txt")" != "${REPEAT_SEED}" ||
            "$(awk -F= '$1 == "num_states" {print $2}' "${REPEAT_DIR}/repeat_manifest.txt")" != "${NUM_ENVS}" ]]; then
        echo "Completed ${REPEAT_NAME} failed resume integrity checks." >&2
        exit 1
      fi
      printf 'Resume: keeping completed %s (%s pickle files).\n' \
        "${REPEAT_NAME}" "${REPEAT_PICKLES}"
      continue
    fi
    if [[ "${REPEAT_STATUS}" == "running" ]]; then
      echo "Refusing to resume while ${REPEAT_NAME} is marked running." >&2
      exit 1
    fi
    if [[ "${REPEAT_PICKLES}" -ne 0 ]]; then
      echo "Refusing to archive incomplete ${REPEAT_NAME} with ${REPEAT_PICKLES} pickle files." >&2
      exit 1
    fi
    if [[ "${READ_ONLY_RESUME_DRY_RUN}" == "1" ]]; then
      printf 'Resume dry-run: would archive zero-episode %s before recollection.\n' \
        "${REPEAT_NAME}"
    else
      FAILED_ATTEMPT_DIR="${RUN_DIR}/failed_attempts/${REPEAT_NAME}-${RUN_STAMP}-pid$$"
      mkdir -p "$(dirname "${FAILED_ATTEMPT_DIR}")"
      mv "${REPEAT_DIR}" "${FAILED_ATTEMPT_DIR}"
      printf 'Resume: archived zero-episode %s to %s.\n' \
        "${REPEAT_NAME}" "${FAILED_ATTEMPT_DIR}"
    fi
  fi

  CMD=(
    python "${ENTRYPOINT}"
    --config-path "${CONFIG_DIR}"
    --config-name goal9_sft_rollout
    "$@"
    "runner.ckpt_path=null"
    "env.eval.task_id_filter=[9]"
    "env.eval.total_num_envs=${NUM_ENVS}"
    "env.eval.rollout_epoch=1"
    "env.eval.auto_reset=false"
    "env.eval.ignore_terminations=true"
    "env.eval.max_episode_steps=320"
    "env.eval.max_steps_per_rollout_epoch=320"
    "env.eval.seed=0"
    "env.eval.use_fixed_reset_state_ids=true"
    "env.eval.use_ordered_reset_state_ids=true"
    "env.eval.is_eval=true"
    "rollout.seed=${REPEAT_SEED}"
    "rollout.model.model_path=${TASK9_RECAP_SFT_PATH}"
    "rollout.model.num_action_chunks=5"
    "rollout.model.num_steps=5"
    "rollout.model.add_value_head=false"
    "rollout.model.openpi.noise_method=flow_sde"
    "rollout.model.openpi.noise_level=0.3"
    "runner.logger.experiment_name=goal9_sft_collect_${PROFILE}_${REPEAT_NAME}"
  )

  if [[ "${READ_ONLY_RESUME_DRY_RUN}" == "1" ]]; then
    printf 'Resume dry-run: would collect %s with command: ' "${REPEAT_NAME}"
    printf '%q ' "${CMD[@]}"
    printf '\n'
    continue
  fi

  mkdir -p -- "${REPEAT_DIR}"
  export TASK9_RECAP_COLLECT_DIR="${REPEAT_DIR}"
  printf '%q ' "${CMD[@]}" > "${REPEAT_DIR}/command.sh"
  printf '\n' >> "${REPEAT_DIR}/command.sh"
  {
    printf 'repeat_id=%s\n' "${repeat_id}"
    printf 'rollout_seed=%s\n' "${REPEAT_SEED}"
    printf 'num_states=%s\n' "${NUM_ENVS}"
  } > "${REPEAT_DIR}/repeat_manifest.txt"

  if [[ "${DRY_RUN_MODE}" == "1" ]]; then
    printf 'planned\n' > "${REPEAT_DIR}/STATUS"
    continue
  fi

  mkdir -p "${REPEAT_DIR}/dataset/raw"
  printf 'running\n' > "${REPEAT_DIR}/STATUS"
  date --iso-8601=seconds > "${REPEAT_DIR}/started_at.txt"
  set +e
  "${CMD[@]}" 2>&1 | tee "${REPEAT_DIR}/collect.log"
  COLLECT_EXIT=${PIPESTATUS[0]}
  set -e
  date --iso-8601=seconds > "${REPEAT_DIR}/finished_at.txt"

  if [[ ${COLLECT_EXIT} -ne 0 ]]; then
    printf 'failed:%s\n' "${COLLECT_EXIT}" > "${REPEAT_DIR}/STATUS"
    printf 'failed:repeat_%02d:%s\n' "${repeat_id}" "${COLLECT_EXIT}" > "${STATUS_FILE}"
    exit "${COLLECT_EXIT}"
  fi
  printf 'completed\n' > "${REPEAT_DIR}/STATUS"
done

if [[ "${DRY_RUN_MODE}" == "1" ]]; then
  if [[ "${READ_ONLY_RESUME_DRY_RUN}" == "1" ]]; then
    printf 'Resume dry-run only. No files were changed under %s\n' "${RUN_DIR}"
  else
    printf 'planned\n' > "${STATUS_FILE}"
    date --iso-8601=seconds > "${RUN_DIR}/finished_at.txt"
    printf 'Dry run only. Repeat commands written under %s\n' "${RUN_DIR}/repeats"
  fi
  exit 0
fi

python "${TASK_DIR}/tools/validate_raw_rollouts.py" \
  "${RUN_DIR}/repeats" \
  --output-dir "${RUN_DIR}/validation" \
  --expected-action-dim 7 \
  --expected-steps 320 \
  --stable-steps 25 \
  --expected-episodes "${EXPECTED_EPISODES}" \
  --expected-state-repeats "${REPEATS}" \
  --expected-unique-states "${NUM_ENVS}" \
  2>&1 | tee "${RUN_DIR}/validation.log"

printf 'completed\n' > "${STATUS_FILE}"
date --iso-8601=seconds > "${RUN_DIR}/finished_at.txt"
printf 'Collection complete: %s\n' "${RUN_DIR}"
