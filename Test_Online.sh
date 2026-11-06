#!/usr/bin/env bash
set -euo pipefail

###################################################
# Evaluate saved incremental checkpoints for GOAL.
# Default paths are under the current repository:
#   log_online/<dataset>/GOAL_Sessions5/checkpoints/model_session-*_best.pt
#   log_online/<dataset>/GOAL_Sessions5/online_dataset_dict.txt
###################################################

PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
cd "${PROJECT_DIR}"

DATASET="${DATASET:-cifar100}"
SESSION_NUM="${SESSION_NUM:-5}"
SEED="${SEED:-0}"
SHUFFLE_CLASSES="${SHUFFLE_CLASSES:-1}"
EXP_ROOT="${EXP_ROOT:-${PROJECT_DIR}/log_online}"

case "${DATASET}" in
    cifar100|imagenet_100)
        NUM_OLD_CLASSES="${NUM_OLD_CLASSES:-50}"
        ;;
    cub|tiny_imagenet)
        NUM_OLD_CLASSES="${NUM_OLD_CLASSES:-100}"
        ;;
    *)
        echo "Unsupported DATASET=${DATASET}" >&2
        exit 1
        ;;
esac
EXP_NAME="${EXP_NAME:-GOAL_Sessions${SESSION_NUM}}"
EXP_DIR="${EXP_DIR:-${EXP_ROOT}/${DATASET}/${EXP_NAME}}"

python -m Goal_test_online \
    --dataset_name "${DATASET}" \
    --exp_dir "${EXP_DIR}" \
    --num_old_classes "${NUM_OLD_CLASSES}" \
    --continual_session_num "${SESSION_NUM}" \
    --shuffle_classes "${SHUFFLE_CLASSES}" \
    --seed "${SEED}"
