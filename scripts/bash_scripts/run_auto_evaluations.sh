#!/usr/bin/env bash
# Run evaluations for selected tasks and post-process results.
#
# Usage:
#   bash run_auto_evaluations.sh
# The script reuses run_evaluation.sh for generation, then runs the evaluators in
# evaluate/. Minesweeper trajectories are cleaned with output/clean_for_minesweeper.py
# before computing metrics.

set -euo pipefail

BASE_DIR="/p/fzv6enresearch/xwl/paprika"
RUN_EVAL_SCRIPT="${BASE_DIR}/scripts/bash_scripts/run_evaluation.sh"


declare -A TASK_INDEX=(
  ["wordle"]=4
  ["battleship"]=7
  ["mastermind"]=6
  ["minesweeper"]=8
)

declare -A TASK_END=(
  ["wordle"]=800
  ["battleship"]=200
  ["mastermind"]=500
  ["minesweeper"]=200
)

TASKS=("wordle" "battleship" "mastermind" "minesweeper")

MODEL_PATH="${MODEL_PATH:-${1:-/bigtemp/fzv6en/xwl/paprika/savecheckpoint/paprika_Meta-Llama-3.1-8B_change_cot_1-Instruct/checkpoint-43}}"

# 动态根据模型路径生成唯一输出目录
MODEL_NAME=$(basename "${MODEL_PATH}")
MODEL_PARENT=$(basename "$(dirname "${MODEL_PATH}")")
MODEL_TAG="${MODEL_PARENT}_${MODEL_NAME}"
OUTPUT_BASE="${BASE_DIR}/output"

RESULTS_DIR="${BASE_DIR}/output/${MODEL_TAG}/auto_eval_results"
mkdir -p "${RESULTS_DIR}"




for task in "${TASKS[@]}"; do
  echo "===================="
  echo "[INFO] Evaluating task: ${task}"

  export TASK_NUM=${TASK_INDEX[$task]}
  export START_INDEX=${START_INDEX:-0}
  export END_INDEX=${TASK_END[$task]}
  export DATA_TYPE=${DATA_TYPE:-eval}
  export AGENT_MODEL_NAME="${MODEL_PATH}"
  export AGENT_SAVE_FILE_NAME="${MODEL_TAG}"

  bash "${RUN_EVAL_SCRIPT}"

  SAVE_DIR="${BASE_DIR}/output/${task}_${DATA_TYPE}"
  if [[ ! -d "${SAVE_DIR}" ]]; then
    echo "[ERROR] Expected save directory not found: ${SAVE_DIR}" >&2
    exit 1
  fi

  JSON_PATH=$(ls -t "${SAVE_DIR}"/*.json 2>/dev/null | head -n1 || true)
  if [[ -z "${JSON_PATH}" ]]; then
    echo "[ERROR] No JSON output found in ${SAVE_DIR}" >&2
    exit 1
  fi

  echo "[INFO] Latest JSON file: ${JSON_PATH}"

  if [[ "${task}" == "minesweeper" ]]; then
    echo "[INFO] Cleaning minesweeper trajectories..."
    JSON_PATH=$(python - "${JSON_PATH}" <<'PY'
import sys
from output.clean_for_minesweeper import clean_file
print(clean_file(sys.argv[1]), end="")
PY
)
    echo "[INFO] Cleaned JSON file: ${JSON_PATH}"
  fi

  ACC_OUTPUT="${RESULTS_DIR}/${task}_acc.json"
  python "${BASE_DIR}/evaluate/evaluate_acc.py" "${JSON_PATH}" > "${ACC_OUTPUT}"
  echo "[INFO] Saved accuracy metrics to ${ACC_OUTPUT}"

  CONV_OUTPUT="${RESULTS_DIR}/${task}_conversation.json"
  python "${BASE_DIR}/evaluate/eval_conversation.py" "${JSON_PATH}" > "${CONV_OUTPUT}"
  echo "[INFO] Saved conversation metrics to ${CONV_OUTPUT}"
done

echo "===================="
echo "[INFO] Evaluation completed. Results stored in ${RESULTS_DIR}"
