#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${PROJECT_DIR}"

###################################################
# Base Session Train Script
###################################################
hostname
nvidia-smi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-7}"

python -m   Goal_train \
            --dataset_name 'cifar100' \
            --batch_size 128 \
            --transform 'imagenet' \
            --shuffle_classes 0 \
            --lr 0.1 \
            --memax_weight 1 \
            --eval_funcs 'v2' \
            --num_old_classes 50 \
            --prop_train_labels 0.8 \
            --train_session offline \
            --epochs_offline 100 \
            --continual_session_num 5 \
            --online_novel_unseen_num 400 \
            --online_old_seen_num 25 \
            --online_novel_seen_num 25


python -m   Goal_train \
            --dataset_name 'cub' \
            --batch_size 128 \
            --transform 'imagenet' \
            --shuffle_classes 0 \
            --lr 0.1 \
            --memax_weight 2 \
            --eval_funcs 'v2' \
            --num_old_classes 100 \
            --prop_train_labels 0.8 \
            --train_session offline \
            --epochs_offline 100 \
            --continual_session_num 5 \
            --online_novel_unseen_num 25 \
            --online_old_seen_num 5 \
            --online_novel_seen_num 5




python -m   Goal_train \
            --dataset_name 'imagenet_100' \
            --batch_size 128 \
            --transform 'imagenet' \
            --shuffle_classes 0 \
            --lr 0.1 \
            --memax_weight 1 \
            --eval_funcs 'v2' \
            --num_old_classes 50 \
            --prop_train_labels 0.8 \
            --train_session offline \
            --epochs_offline 100 \
            --continual_session_num 5 \
            --online_novel_unseen_num 1000 \
            --online_old_seen_num 60 \
            --online_novel_seen_num 60



python -m   Goal_train \
            --dataset_name 'tiny_imagenet' \
            --batch_size 128 \
            --transform 'imagenet' \
            --shuffle_classes 0 \
            --lr 0.1 \
            --memax_weight 1 \
            --eval_funcs 'v2' \
            --num_old_classes 100 \
            --prop_train_labels 0.8 \
            --train_session offline \
            --epochs_offline 100 \
            --continual_session_num 5 \
            --online_novel_unseen_num 400 \
            --online_old_seen_num 25 \
            --online_novel_seen_num 25
