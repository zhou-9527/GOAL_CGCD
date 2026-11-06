#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${PROJECT_DIR}"

###################################################
# Online incremental train script for GOAL
###################################################

hostname
nvidia-smi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-3}"

COMMON_ONLINE_ARGS=(
    --batch_size 128
    --transform imagenet
    --shuffle_classes 1
    --seed 0
    --eval_funcs v2
    --prop_train_labels 0.8
    --train_session online
    --epochs_online_per_session 30
    --continual_session_num 5
    --mask 0
    --combo_module proto_replay
    --head_filter_ratio 0.5
    --old_proto_start_weight 3.0
    --old_proto_end_weight 1.0
    --old_proto_warmup_epochs 10
    --etf_unsup_weight 2
)

###################################################
# CIFAR100
###################################################
python -m Goal_train \
    "${COMMON_ONLINE_ARGS[@]}" \
    --dataset_name cifar100 \
    --load_offline_id Old50_Ratio0.8 \
    --memax_weight 1 \
    --memax_old_new_weight 1 \
    --memax_old_in_weight 1 \
    --memax_new_in_weight 1 \
    --num_old_classes 50 \
    --online_novel_unseen_num 400 \
    --online_old_seen_num 25 \
    --online_novel_seen_num 25 \
    --top_percentage 0.7

###################################################
# CUB
###################################################
python -m Goal_train \
    "${COMMON_ONLINE_ARGS[@]}" \
    --dataset_name cub \
    --load_offline_id Old100_Ratio0.8 \
    --memax_weight 1 \
    --memax_old_new_weight 0.5 \
    --memax_old_in_weight 0.5 \
    --memax_new_in_weight 0.5 \
    --num_old_classes 100 \
    --online_novel_unseen_num 25 \
    --online_old_seen_num 5 \
    --online_novel_seen_num 5 \
    --top_percentage 0.7

###################################################
# ImageNet100
###################################################
python -m Goal_train \
    "${COMMON_ONLINE_ARGS[@]}" \
    --dataset_name imagenet_100 \
    --load_offline_id Old50_Ratio0.8 \
    --memax_weight 1 \
    --memax_old_new_weight 1 \
    --memax_old_in_weight 1 \
    --memax_new_in_weight 1 \
    --num_old_classes 50 \
    --online_novel_unseen_num 1000 \
    --online_old_seen_num 60 \
    --online_novel_seen_num 60 \
    --top_percentage 0.7

###################################################
# TinyImageNet
###################################################
python -m Goal_train \
    "${COMMON_ONLINE_ARGS[@]}" \
    --dataset_name tiny_imagenet \
    --load_offline_id Old100_Ratio0.8 \
    --memax_weight 1 \
    --memax_old_new_weight 2 \
    --memax_old_in_weight 0.5 \
    --memax_new_in_weight 2 \
    --num_old_classes 100 \
    --online_novel_unseen_num 400 \
    --online_old_seen_num 25 \
    --online_novel_seen_num 25 \
    --top_percentage 0.6
