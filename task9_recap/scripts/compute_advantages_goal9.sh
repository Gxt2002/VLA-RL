#!/usr/bin/env bash
set -euo pipefail
umask 077

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LAUNCHER_PATH="${SCRIPT_DIR}/compute_advantages_goal9.sh"
TASK_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_PATH="$(cd "${TASK_DIR}/.." && pwd)"
PYTHON_BIN="${REPO_PATH}/.venv-openpi-libero/bin/python"
TORCHRUN_BIN="${REPO_PATH}/.venv-openpi-libero/bin/torchrun"
CONFIG_DIR="${TASK_DIR}/configs/process"
CONFIG_PATH="${CONFIG_DIR}/compute_advantages_goal9.yaml"
CORE_SCRIPT="${REPO_PATH}/examples/recap/process/compute_advantages.py"
PREFLIGHT_TOOL="${TASK_DIR}/tools/preflight_advantages.py"
VALIDATOR_TOOL="${TASK_DIR}/tools/validate_advantages.py"
PUBLISH_TOOL="${TASK_DIR}/tools/publish_advantages.py"
RUNTIME_TOOL="${TASK_DIR}/tools/advantage_runtime_goal9.py"
DATA_ROOT="${TASK_DIR}/data/goal9_sft_r1"
FINAL_TAG="goal9_sft_r1"
RETURNS_TAG="goal9_sft_r1"

VALUE_CHECKPOINT=""
VALUE_SELECTION_REPORT=""
TOKENIZER_PATH=""
SIGLIP_PATH=""
GEMMA3_PATH=""
NPROC=1
PREFLIGHT_ONLY=0

usage() {
  cat <<'EOF'
Usage:
  compute_advantages_goal9.sh \
    --value-checkpoint PATH \
    --value-selection-report REPORT_JSON \
    --tokenizer-path PATH \
    --siglip-path PATH \
    --gemma3-path PATH \
    [--nproc N] [--preflight-only]

The ValueNet checkpoint and its immutable all-gates-passed final selection
report are mandatory and have no defaults. Protocol-critical Hydra overrides
are intentionally not accepted.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --value-checkpoint)
      [[ $# -ge 2 ]] || { usage >&2; exit 2; }
      VALUE_CHECKPOINT="$2"
      shift 2
      ;;
    --value-selection-report)
      [[ $# -ge 2 ]] || { usage >&2; exit 2; }
      VALUE_SELECTION_REPORT="$2"
      shift 2
      ;;
    --tokenizer-path)
      [[ $# -ge 2 ]] || { usage >&2; exit 2; }
      TOKENIZER_PATH="$2"
      shift 2
      ;;
    --siglip-path)
      [[ $# -ge 2 ]] || { usage >&2; exit 2; }
      SIGLIP_PATH="$2"
      shift 2
      ;;
    --gemma3-path)
      [[ $# -ge 2 ]] || { usage >&2; exit 2; }
      GEMMA3_PATH="$2"
      shift 2
      ;;
    --nproc)
      [[ $# -ge 2 ]] || { usage >&2; exit 2; }
      NPROC="$2"
      shift 2
      ;;
    --preflight-only)
      PREFLIGHT_ONLY=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown or forbidden argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

for value_name in VALUE_CHECKPOINT VALUE_SELECTION_REPORT TOKENIZER_PATH SIGLIP_PATH GEMMA3_PATH; do
  if [[ -z "${!value_name}" ]]; then
    echo "Missing mandatory argument for ${value_name}." >&2
    usage >&2
    exit 2
  fi
  if [[ ! -e "${!value_name}" ]]; then
    echo "Required input path for ${value_name} does not exist: ${!value_name}" >&2
    exit 2
  fi
done
if [[ ! "${NPROC}" =~ ^[1-9][0-9]*$ ]]; then
  echo "--nproc must be a positive integer." >&2
  exit 2
fi
required_files=(
  "${PYTHON_BIN}"
  "${CONFIG_PATH}"
  "${CORE_SCRIPT}"
  "${PREFLIGHT_TOOL}"
  "${VALIDATOR_TOOL}"
  "${PUBLISH_TOOL}"
  "${RUNTIME_TOOL}"
)
for required_file in "${required_files[@]}"; do
  if [[ ! -f "${required_file}" && ! -x "${required_file}" ]]; then
    echo "Missing required file: ${required_file}" >&2
    exit 2
  fi
done
if [[ "${NPROC}" -gt 1 && ! -x "${TORCHRUN_BIN}" ]]; then
  echo "Missing torchrun executable: ${TORCHRUN_BIN}" >&2
  exit 2
fi
if [[ ! -d "${DATA_ROOT}" ]]; then
  echo "Missing formal Goal-9 dataset: ${DATA_ROOT}" >&2
  exit 2
fi

VALUE_CHECKPOINT="$(realpath -e -- "${VALUE_CHECKPOINT}")"
VALUE_SELECTION_REPORT="$(realpath -e -- "${VALUE_SELECTION_REPORT}")"
TOKENIZER_PATH="$(realpath -e -- "${TOKENIZER_PATH}")"
SIGLIP_PATH="$(realpath -e -- "${SIGLIP_PATH}")"
GEMMA3_PATH="$(realpath -e -- "${GEMMA3_PATH}")"
RUN_ID="${TASK9_RECAP_ADVANTAGE_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)-n50-q30-pid$$}"
if [[ ! "${RUN_ID}" =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "Unsafe TASK9_RECAP_ADVANTAGE_RUN_ID: ${RUN_ID}" >&2
  exit 2
fi
STAGE_TAG="${FINAL_TAG}__staging_${RUN_ID}"
RUN_PARENT="${TASK_DIR}/runs/advantages"
RUN_DIR="${RUN_PARENT}/${RUN_ID}"
WORK_TMPDIR="${RUN_DIR}/tmp"
if [[ -e "${RUN_DIR}" || -L "${RUN_DIR}" ]]; then
  echo "Refusing to reuse advantage run directory: ${RUN_DIR}" >&2
  exit 2
fi
mkdir -p "${RUN_PARENT}"
if ! mkdir "${RUN_DIR}"; then
  echo "Could not atomically create advantage run directory: ${RUN_DIR}" >&2
  exit 2
fi
mkdir "${WORK_TMPDIR}"
STATUS_FILE="${RUN_DIR}/STATUS"
PREFLIGHT_REPORT="${RUN_DIR}/preflight.json"
STAGE_VALIDATION="${RUN_DIR}/stage_validation.json"
FINAL_VALIDATION="${RUN_DIR}/validation_summary.json"
MANIFEST_PATH="${DATA_ROOT}/advantages_${FINAL_TAG}_manifest.json"
COMMITTED=0
PREFLIGHT_PASSED=0

write_status() {
  local value="$1"
  printf '%s\n' "${value}" >"${STATUS_FILE}.tmp"
  mv "${STATUS_FILE}.tmp" "${STATUS_FILE}"
}

record_command() {
  local output_path="$1"
  shift
  {
    printf '%q ' "$@"
    printf '\n'
  } >"${output_path}"
}

cleanup_uncommitted_outputs() {
  local split
  local split_paths
  if [[ "${PREFLIGHT_PASSED}" != "1" || "${COMMITTED}" == "1" ]]; then
    return
  fi
  for split in value_train value_val holdout; do
    split_paths=(
      "${DATA_ROOT}/${split}/meta/advantages_${STAGE_TAG}.parquet"
      "${DATA_ROOT}/${split}/meta/advantages_${FINAL_TAG}.parquet"
      "${DATA_ROOT}/${split}/mixture_config.yaml"
      "${DATA_ROOT}/${split}/meta/.advantages_${FINAL_TAG}.${RUN_ID}.partial.parquet"
      "${DATA_ROOT}/${split}/.mixture_config.${RUN_ID}.partial.yaml"
    )
    rm -f -- "${split_paths[@]}"
  done
  rm -f -- \
    "${MANIFEST_PATH}" \
    "${DATA_ROOT}/.advantages_${FINAL_TAG}_manifest.${RUN_ID}.partial.json"
}

finish_run() {
  local exit_code=$?
  trap - EXIT INT TERM
  cleanup_uncommitted_outputs
  date -u --iso-8601=seconds >"${RUN_DIR}/finished_at.txt"
  if [[ "${COMMITTED}" != "1" && "$(<"${STATUS_FILE}")" == "running" ]]; then
    if [[ ${exit_code} -eq 130 || ${exit_code} -eq 143 ]]; then
      write_status "interrupted"
    else
      write_status "failed:${exit_code}"
    fi
  fi
  exit "${exit_code}"
}
trap finish_run EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

write_status "running"
date -u --iso-8601=seconds >"${RUN_DIR}/started_at.txt"
cp "${CONFIG_PATH}" "${RUN_DIR}/config.yaml"

export REPO_PATH
export PYTHONPATH="${REPO_PATH}:${PYTHONPATH:-}"
export TASK9_RECAP_DATA_ROOT="${DATA_ROOT}"
export TASK9_RECAP_VALUE_CHECKPOINT="${VALUE_CHECKPOINT}"
export TASK9_RECAP_VALUE_SELECTION_REPORT="${VALUE_SELECTION_REPORT}"
export TASK9_RECAP_VALUE_TOKENIZER_PATH="${TOKENIZER_PATH}"
export TASK9_RECAP_VALUE_SIGLIP_PATH="${SIGLIP_PATH}"
export TASK9_RECAP_VALUE_GEMMA3_PATH="${GEMMA3_PATH}"
export TASK9_RECAP_ADVANTAGE_CACHE_DIR="${TASK_DIR}/cache"
export TASK9_RECAP_ADVANTAGE_IPC_TMPDIR="/tmp/t9a"
export TASK9_RECAP_ADVANTAGE_WORK_TMPDIR="${WORK_TMPDIR}"
export HF_HOME="${TASK9_RECAP_ADVANTAGE_CACHE_DIR}/huggingface"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export TMPDIR="${TASK9_RECAP_ADVANTAGE_IPC_TMPDIR}"
export TOKENIZERS_PARALLELISM=false
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HYDRA_FULL_ERROR=1

mkdir -p -- "${HF_HOME}" "${HF_DATASETS_CACHE}" "${TMPDIR}"
runtime_probe_command=(
  "${PYTHON_BIN}"
  "${RUNTIME_TOOL}"
  --repo-root "${REPO_PATH}"
  --run-dir "${RUN_DIR}"
  --num-workers 4
  --nproc "${NPROC}"
)
record_command "${RUN_DIR}/runtime_probe_command.sh" "${runtime_probe_command[@]}"
"${runtime_probe_command[@]}" >"${RUN_DIR}/runtime_probe.json.tmp"
mv "${RUN_DIR}/runtime_probe.json.tmp" "${RUN_DIR}/runtime_probe.json"

preflight_command=(
  "${PYTHON_BIN}"
  "${PREFLIGHT_TOOL}"
  --dataset-root "${DATA_ROOT}"
  --returns-tag "${RETURNS_TAG}"
  --final-tag "${FINAL_TAG}"
  --stage-tag "${STAGE_TAG}"
  --value-checkpoint "${VALUE_CHECKPOINT}"
  --value-selection-report "${VALUE_SELECTION_REPORT}"
  --tokenizer-path "${TOKENIZER_PATH}"
  --siglip-path "${SIGLIP_PATH}"
  --gemma3-path "${GEMMA3_PATH}"
  --config "${CONFIG_PATH}"
  --source-file "${CORE_SCRIPT}"
  --source-file "${CONFIG_PATH}"
  --source-file "${LAUNCHER_PATH}"
  --source-file "${PREFLIGHT_TOOL}"
  --source-file "${VALIDATOR_TOOL}"
  --source-file "${PUBLISH_TOOL}"
  --source-file "${RUNTIME_TOOL}"
)
record_command "${RUN_DIR}/preflight_command.sh" "${preflight_command[@]}"
"${preflight_command[@]}" >"${PREFLIGHT_REPORT}.tmp"
mv "${PREFLIGHT_REPORT}.tmp" "${PREFLIGHT_REPORT}"
PREFLIGHT_PASSED=1

if [[ "${PREFLIGHT_ONLY}" == "1" ]]; then
  write_status "preflight_completed"
  COMMITTED=1
  echo "Read-only preflight passed: ${PREFLIGHT_REPORT}"
  exit 0
fi

compute_args=(
  "${CORE_SCRIPT}"
  --config-path "${CONFIG_DIR}"
  --config-name compute_advantages_goal9
  "advantage.tag=${STAGE_TAG}"
)
if [[ "${NPROC}" -eq 1 ]]; then
  compute_command=("${PYTHON_BIN}" "${compute_args[@]}")
else
  MASTER_PORT="${MASTER_PORT:-29650}"
  if [[ ! "${MASTER_PORT}" =~ ^[0-9]+$ ]]; then
    echo "MASTER_PORT must be numeric." >&2
    exit 2
  fi
  compute_command=(
    "${TORCHRUN_BIN}"
    "--nproc_per_node=${NPROC}"
    "--master_port=${MASTER_PORT}"
    "${compute_args[@]}"
  )
fi
record_command "${RUN_DIR}/compute_command.sh" "${compute_command[@]}"

set -o pipefail
"${compute_command[@]}" 2>&1 | tee "${RUN_DIR}/compute_advantages.log"

stage_validate_command=(
  "${PYTHON_BIN}"
  "${VALIDATOR_TOOL}"
  --dataset-root "${DATA_ROOT}"
  --advantage-tag "${STAGE_TAG}"
  --returns-tag "${RETURNS_TAG}"
  --preflight-report "${PREFLIGHT_REPORT}"
  --output "${STAGE_VALIDATION}"
)
record_command "${RUN_DIR}/stage_validation_command.sh" "${stage_validate_command[@]}"
"${stage_validate_command[@]}" 2>&1 | tee "${RUN_DIR}/stage_validation.log"

publish_command=(
  "${PYTHON_BIN}"
  "${PUBLISH_TOOL}"
  --dataset-root "${DATA_ROOT}"
  --stage-tag "${STAGE_TAG}"
  --final-tag "${FINAL_TAG}"
  --run-id "${RUN_ID}"
  --preflight-report "${PREFLIGHT_REPORT}"
  --stage-validation "${STAGE_VALIDATION}"
)
record_command "${RUN_DIR}/publish_command.sh" "${publish_command[@]}"
"${publish_command[@]}" 2>&1 | tee "${RUN_DIR}/publish.log"

final_validate_command=(
  "${PYTHON_BIN}"
  "${VALIDATOR_TOOL}"
  --dataset-root "${DATA_ROOT}"
  --advantage-tag "${FINAL_TAG}"
  --returns-tag "${RETURNS_TAG}"
  --preflight-report "${PREFLIGHT_REPORT}"
  --manifest "${MANIFEST_PATH}"
  --require-canonical
  --output "${FINAL_VALIDATION}"
  --tensorboard-dir "${RUN_DIR}/tensorboard"
)
record_command "${RUN_DIR}/final_validation_command.sh" "${final_validate_command[@]}"
"${final_validate_command[@]}" 2>&1 | tee "${RUN_DIR}/validate_advantages.log"

COMMITTED=1
write_status "completed"
echo "Formal Goal-9 advantages committed: ${MANIFEST_PATH}"
echo "Validation summary: ${FINAL_VALIDATION}"
echo "TensorBoard: tensorboard --logdir ${RUN_DIR}/tensorboard"
