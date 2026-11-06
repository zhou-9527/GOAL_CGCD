# GOAL: Geometrically Optimal Alignment for Continual Generalized Category Discovery

<p align="center">
  <a href="https://arxiv.org/abs/2602.19872"><img src="https://img.shields.io/badge/arXiv-2602.19872-b31b1b.svg" alt="arXiv"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License: MIT"></a>
</p>

<p align="center">
  Official PyTorch implementation of <b>GOAL: Geometrically Optimal Alignment for Continual Generalized Category Discovery</b>.<br>
  Jizhou Han, Chenhao Ding, SongLin Dong, Yuhang He, Shaokun Wang, Qiang Wang, and Yihong Gong
</p>

## Overview

Continual Generalized Category Discovery (C-GCD) requires a model to discover novel classes from a stream of unlabeled data while retaining knowledge of previously learned classes. Each incremental session contains a mixture of old and novel classes without annotations.

GOAL pre-assigns and fixes an Equiangular Tight Frame (ETF) classifier throughout continual learning. This globally consistent geometry supports supervised alignment in the labeled base session and confidence-guided alignment in later unlabeled sessions, allowing new classes to be integrated without changing the target structure of old classes.

<p align="center">
  <img src="assets/Fig1.jpg" width="96%" alt="Motivation and overview of GOAL for continual generalized category discovery">
</p>

<p align="center">
  <img src="assets/main.jpg" width="96%" alt="GOAL framework">
</p>

## Repository structure

```text
GOAL_CGCD/
├── Goal_train.py               # Base-session and incremental-session training
├── Goal_test_online.py         # Evaluation of incremental checkpoints
├── ETFHead.py                  # ETF classifier and dot-regression loss
├── config.py                   # Dataset, backbone, split, and output paths
├── Base_Session_train.sh       # Base-session training presets
├── Inc_Session5_train.sh       # Five-session incremental preset
├── Inc_Session10_train.sh      # Ten-session incremental preset
├── Test_Online.sh              # Evaluate saved incremental checkpoints
├── data/                       # Dataset loaders and augmentations
├── models/                     # ViT backbone and learning utilities
├── project_utils/              # Logging and clustering metrics
├── ssb_splits/                 # Fine-grained dataset class splits
└── assets/                     # README figures
```

## Installation

The reference environment uses Linux, Python 3.9, PyTorch 1.10.0, and torchvision 0.11.1.

```bash
conda create -n goal python=3.9 -y
conda activate goal
pip install -r requirements.txt
```

`ETFHead.py` uses the legacy `mmcv.runner` and MMClassification 0.x APIs. Compatible versions are pinned in `requirements.txt`; MMCV 2.x and MMClassification 1.x are not drop-in replacements for these imports.

## Data preparation

The provided experiments cover four C-GCD benchmarks:

- CIFAR-100
- CUB-200-2011
- TinyImageNet
- ImageNet-100

Download and extract the datasets, then update the corresponding paths in `config.py`:

```python
cifar_100_root = '/path/to/cifar100/root'
tiny_imagenet_root = '/path/to/tiny-imagenet/root'
cub_root = '/path/to/CUB/root'
imagenet_root = '/path/to/imagenet/root'
```

For CUB and the other fine-grained datasets, set `osr_split_dir` to the absolute path of the included `ssb_splits/` directory.

## DINO backbone

GOAL uses the DINO ViT-B/16 backbone. Download the backbone-only checkpoint from the [official DINO repository](https://github.com/facebookresearch/dino):

```bash
wget https://dl.fbaipublicfiles.com/dino/dino_vitbase16_pretrain/dino_vitbase16_pretrain.pth
```

Then set the checkpoint path in `config.py`:

```python
dino_pretrain_path = '/path/to/dino_vitbase16_pretrain.pth'
```

By default, training outputs are created under the current repository: `log_offline/` for base-session checkpoints and `log_online/` for incremental-session checkpoints. You can override the root with the `EXP_ROOT_HAPPY` environment variable or the training `--exp_root` argument.

## Training

Training has two stages: labeled base-session training followed by unlabeled incremental-session training. Each shell script contains commands for multiple datasets and executes them sequentially. Comment out the dataset blocks that you do not need. Select an available GPU through `CUDA_VISIBLE_DEVICES`, for example:

```bash
CUDA_VISIBLE_DEVICES=0 bash Inc_Session5_train.sh
```

The incremental scripts use a shuffled novel-class order with `--shuffle_classes 1 --seed 0`. Dataset-specific training parameters are defined in the corresponding scripts.

### 1. Base session

```bash
bash Base_Session_train.sh
```

The base experiments generate checkpoints such as:

```text
./log_offline/<dataset>/<offline_id>/checkpoints/model_best.pt
```

Typical offline experiment IDs are `Old50_Ratio0.8` for CIFAR-100 and ImageNet-100, and `Old100_Ratio0.8` for CUB and TinyImageNet.

### 2. Five incremental sessions

```bash
bash Inc_Session5_train.sh
```

For every dataset, ensure that `--load_offline_id` matches the directory produced by its base-session experiment under `./log_offline/<dataset>/`. Incremental outputs are saved as `./log_online/<dataset>/GOAL_Sessions5/` for the five-session script and `./log_online/<dataset>/GOAL_Sessions10/` for the ten-session script.

These experiment paths are reused on subsequent runs. Back up an existing experiment before rerunning the same dataset and session count.

### 3. Ten incremental sessions

The ten-session preset includes CIFAR-100 and TinyImageNet:

```bash
bash Inc_Session10_train.sh
```

Each incremental session is trained for 30 epochs by default.

## Pretrained checkpoints

Download the pretrained checkpoints and experiment logs from Baidu Netdisk:

| Archive | Contents | Download | Extraction code |
| --- | --- | --- | --- |
| `log_offline.zip` | Base-session checkpoints and logs for all four datasets | [Baidu Netdisk](https://pan.baidu.com/s/1KCp_AvVMuLmEPriZSbuWag?pwd=6666) | `6666` |
| `log_online_save.zip` | Incremental-session checkpoints and logs: five sessions for all four datasets, and ten sessions for CIFAR-100 and TinyImageNet | [Baidu Netdisk](https://pan.baidu.com/s/1ZTtk2mi5Zd5mpK8v55gwgg?pwd=6666) | `6666` |

Extract both archives into the repository root, preserving their directory structure:

```text
GOAL_CGCD/
├── log_offline/
│   └── <dataset>/<offline_id>/checkpoints/model_best.pt
└── log_online_save/
    └── <dataset>/<experiment>/  # Sessions5 or Sessions10
        ├── args.txt
        ├── log.txt
        ├── online_dataset_dict.txt
        └── checkpoints/model_session-*_best.pt
```

With the downloaded base-session checkpoints in `./log_offline/`, you can skip base-session training and run the incremental training scripts directly. The saved configuration for each released experiment is recorded in its `args.txt`.

The downloaded incremental checkpoints are under `log_online_save/<dataset>/Sessions5/` or `Sessions10/`. This differs from the default output paths of new training runs, `log_online/<dataset>/GOAL_Sessions5/` or `GOAL_Sessions10/`; use an explicit `EXP_DIR` when evaluating the downloaded checkpoints.

Large checkpoints, experiment logs, and local archives should not be committed to the source-code repository.

For online evaluation, keep each downloaded experiment in this structure:

```text
<experiment_dir>/
├── online_dataset_dict.txt
└── checkpoints/
    ├── model_session-1_best.pt
    ├── model_session-2_best.pt
    └── ...
```

`online_dataset_dict.txt` records the incremental split and novel-class order, so it must remain alongside the checkpoints.

## Evaluation

Use `Test_Online.sh` or `Goal_test_online.py` to evaluate saved incremental checkpoints. The shell script uses the current repository paths by default:

```bash
# Default: CIFAR-100, 5 sessions, checkpoints under ./log_online/cifar100/GOAL_Sessions5/
bash Test_Online.sh

# Evaluate another dataset
DATASET=cub bash Test_Online.sh

# Evaluate a specific experiment directory, for example a timestamped run
DATASET=cifar100 EXP_DIR=/path/to/log_online/cifar100/GOAL_Sessions5 bash Test_Online.sh
```

To evaluate the downloaded incremental checkpoints without renaming their folders:

```bash
# Downloaded CUB checkpoints, 5 sessions
DATASET=cub SESSION_NUM=5 EXP_DIR=./log_online_save/cub/Sessions5 bash Test_Online.sh

# Downloaded CIFAR-100 checkpoints, 10 sessions
DATASET=cifar100 SESSION_NUM=10 EXP_DIR=./log_online_save/cifar100/Sessions10 bash Test_Online.sh
```

For the default newly trained CIFAR-100 experiment (five sessions), the equivalent Python command is:

```bash
python -m Goal_test_online \
    --dataset_name cifar100 \
    --exp_dir ./log_online/cifar100/GOAL_Sessions5 \
    --num_old_classes 50 \
    --continual_session_num 5 \
    --seed 0
```

Default paths derived from `--exp_dir` are:

```text
checkpoints:          <exp_dir>/checkpoints/
dataset split:       <exp_dir>/online_dataset_dict.txt
evaluation results:  <exp_dir>/test_results.txt
```

Use `--weights_dir`, `--online_dict_path`, or `--output_file` to override them. Use `--session N` to evaluate only one session; the default `--session -1` evaluates every session.

Evaluation reports All, Old, and New accuracy using Hungarian matching for label assignment. The reported session average is the arithmetic mean over the evaluated incremental sessions; the base session is not included.

## Citation

If you find this repository useful, please cite:

```bibtex
@article{han2026goal,
  title={GOAL: Geometrically Optimal Alignment for Continual Generalized Category Discovery},
  author={Han, Jizhou and Ding, Chenhao and Dong, SongLin and He, Yuhang and Wang, Shaokun and Wang, Qiang and Gong, Yihong},
  journal={arXiv preprint arXiv:2602.19872},
  year={2026}
}
```

## Acknowledgements

This repository builds upon and is inspired by the following open-source projects:

- [Happy-CGCD](https://github.com/mashijie1028/Happy-CGCD)
- [SimGCD](https://github.com/CVMI-Lab/SimGCD)
- [Generalized Category Discovery](https://github.com/sgvaze/generalized-category-discovery)
- [DINO](https://github.com/facebookresearch/dino)

We thank the authors for making their code publicly available.

## License

This project is released under the [MIT License](LICENSE).

## Contact

For questions, contact Jizhou Han at `jizhou_han@stu.xjtu.edu.cn`.
