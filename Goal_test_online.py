
import argparse
import ast
import os
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.augmentations import get_transform
from data.get_datasets import get_class_splits, ContrastiveLearningViewGenerator, get_datasets
from models.utils_simgcd import DINOHead
from models import vision_transformer as vits
from config import dino_pretrain_path
from project_utils.cluster_and_log_utils import log_accs_from_preds


def str2bool(v):
    if isinstance(v, bool):
        return v
    v = str(v).lower()
    if v in {"1", "true", "t", "yes", "y"}:
        return True
    if v in {"0", "false", "f", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {v}")


def parse_online_dataset_dict(path):
    if path is None or not os.path.isfile(path):
        raise FileNotFoundError(
            f"Training split metadata not found: {path}. "
            "Copy online_dataset_dict.txt together with the checkpoints."
        )

    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    info = {
        "online_dataset_split_dict": None,
        "novel_targets_shuffle": None,
        "num_novel_class_per_session": None,
    }

    markers = [
        "online_dataset_split_dict:",
        "novel_targets_shuffle:",
        "num_novel_class_per_session:",
    ]

    def extract_block(start_key, end_key=None):
        start = text.find(start_key)
        if start < 0:
            return None
        start = start + len(start_key)
        if end_key is None:
            block = text[start:]
        else:
            end = text.find(end_key, start)
            block = text[start:] if end < 0 else text[start:end]
        return block.strip()

    split_str = extract_block(markers[0], markers[1])
    novel_str = extract_block(markers[1], markers[2])
    nper_str = extract_block(markers[2], None)

    if split_str:
        info["online_dataset_split_dict"] = ast.literal_eval(split_str)
    if novel_str:
        novel_str = novel_str.replace("\n", " ")
        print(novel_str)
        info["novel_targets_shuffle"] = [int(x) for x in novel_str.replace("[", "").replace("]", "").split(" ") if x.strip().isdigit()]
        print(info["novel_targets_shuffle"])
    if nper_str:
        info["num_novel_class_per_session"] = int(ast.literal_eval(nper_str))

    return info


def load_split_info_into_args(args, split_info):
    saved_split = split_info.get("online_dataset_split_dict")
    saved_order = split_info.get("novel_targets_shuffle")
    saved_novel_per_session = split_info.get("num_novel_class_per_session")
    if saved_split is None or saved_order is None or saved_novel_per_session is None:
        raise ValueError("online_dataset_dict.txt is incomplete.")

    required_split_keys = {
        "continual_session_num",
        "online_novel_unseen_num",
        "online_old_seen_num",
        "online_novel_seen_num",
    }
    missing_keys = required_split_keys - set(saved_split)
    if missing_keys:
        raise ValueError(
            f"online_dataset_dict.txt split metadata is missing keys: {sorted(missing_keys)}"
        )

    for key in required_split_keys:
        setattr(args, key, saved_split[key])

    expected_novel_per_session = args.num_unlabeled_classes // saved_split["continual_session_num"]
    if saved_novel_per_session != expected_novel_per_session:
        raise ValueError(
            f"Novel classes per session mismatch: expected {expected_novel_per_session}, "
            f"saved {saved_novel_per_session}"
        )

    expected_novel_classes = set(int(x) for x in args.unlabeled_classes)
    saved_novel_classes = set(saved_order)
    if len(saved_order) != len(expected_novel_classes) or saved_novel_classes != expected_novel_classes:
        raise ValueError(
            "Novel class order in online_dataset_dict.txt does not match the selected dataset split. "
            f"Expected classes: {sorted(expected_novel_classes)}; saved order: {saved_order}"
        )

    args.num_novel_class_per_session = saved_novel_per_session
    args.novel_targets_order = list(saved_order)


def validate_checkpoint_files(weights_dir, sessions):
    missing = [
        os.path.join(weights_dir, f"model_session-{session}_best.pt")
        for session in sessions
        if not os.path.isfile(os.path.join(weights_dir, f"model_session-{session}_best.pt"))
    ]
    if missing:
        raise FileNotFoundError(
            "Missing best checkpoints:\n" + "\n".join(missing)
        )
    print(f"[Checkpoint files verified] {len(sessions)} best checkpoints found in {weights_dir}")


def build_parser():
    parser = argparse.ArgumentParser("GOAL online incremental evaluation")

    # paths
    parser.add_argument("--exp_dir", type=str, required=True, help="exp_dir that contains checkpoints and online_dataset_dict.txt")
    parser.add_argument("--weights_dir", type=str, default=None, help="weights_dir that contains checkpoints, default exp_dir/checkpoints")
    parser.add_argument("--online_dict_path", type=str, default=None, help="online_dataset_dict.txt path, default exp_dir/online_dataset_dict.txt")
    parser.add_argument("--output_file", type=str, default=None, help="File to save test results, default exp_dir/test_results.txt")

    # checkpoint
    parser.add_argument("--session", type=int, default=-1, help="Which session to evaluate, default -1 for evaluating all sessions from 1 to continual_session_num")
    parser.add_argument("--ckpt_mode", type=str, default="best", choices=["best"])
    parser.add_argument("--offline_ckpt", type=str, default=None)
    parser.add_argument('--train_session', type=str, default='online', help='options: offline, online')
    parser.add_argument('--load_offline_id', type=str, default="Old50_Ratio0.8_1")

    # dataset / dataloader
    parser.add_argument("--dataset_name", type=str, default="cifar100", choices=["cifar10", "cifar100", "tiny_imagenet", "cub", "imagenet_100", "aircraft", "scars"])
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--num_workers_test", type=int, default=0)
    parser.add_argument("--transform", type=str, default="imagenet")
    parser.add_argument("--use_ssb_splits", action="store_true", default=True)

    # split-related args:
    parser.add_argument("--num_old_classes", type=int, default=100)
    parser.add_argument("--prop_train_labels", type=float, default=0.8)
    parser.add_argument("--continual_session_num", type=int, default=5)
    parser.add_argument("--online_novel_unseen_num", type=int, default=400)
    parser.add_argument("--online_old_seen_num", type=int, default=25)
    parser.add_argument("--online_novel_seen_num", type=int, default=25)
    parser.add_argument("--shuffle_classes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)

    # model
    parser.add_argument("--grad_from_block", type=int, default=11)
    parser.add_argument("--num_mlp_layers", type=int, default=3)
    parser.add_argument("--gpu", type=str, default="cuda:0")

    # eval
    parser.add_argument("--eval_funcs", nargs="+", default=["v2"])
    parser.add_argument("--print_freq", type=int, default=20)
    return parser


def build_model(num_classes, device):
    backbone = vits.__dict__["vit_base"]()
    state_dict = torch.load(dino_pretrain_path, map_location="cpu")
    backbone.load_state_dict(state_dict)

    for p in backbone.parameters():
        p.requires_grad = False

    projector = DINOHead(in_dim=768, out_dim=num_classes, nlayers=3)
    model = nn.Sequential(backbone, projector)
    model.to(device)
    return model


def load_checkpoint_verified(model, ckpt_path, expected_num_classes):
    print(f"[Checkpoint loading] {ckpt_path}", flush=True)
    load_started_at = time.perf_counter()
    # These checkpoints are produced locally by Goal_train.py and contain
    # optimizer/ETF state in addition to the model state.
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    load_seconds = time.perf_counter() - load_started_at
    print(f"[Checkpoint file loaded] {load_seconds:.1f}s", flush=True)
    if not isinstance(ckpt, dict) or "model" not in ckpt:
        raise KeyError(f"Checkpoint does not contain a 'model' state dict: {ckpt_path}")

    model_state = ckpt["model"]
    classifier_key = "1.last_layer.weight_v"
    if classifier_key not in model_state:
        raise KeyError(f"Checkpoint does not contain classifier key '{classifier_key}': {ckpt_path}")

    classifier_shape = tuple(model_state[classifier_key].shape)
    if classifier_shape[0] != expected_num_classes:
        raise ValueError(
            f"Checkpoint classifier output dimension mismatch: "
            f"expected {expected_num_classes}, found {classifier_shape[0]} in {ckpt_path}"
        )

    incompatible = model.load_state_dict(model_state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            f"Strict checkpoint load failed. Missing keys: {incompatible.missing_keys}; "
            f"unexpected keys: {incompatible.unexpected_keys}"
        )

    print(
        f"[Checkpoint load verified] epoch={ckpt.get('epoch', 'unknown')}, "
        f"tensors={len(model_state)}, classifier_shape={classifier_shape}",
        flush=True,
    )
    return ckpt


def infer_num_cur_novel_classes(session_idx0, dataset_name, online_session_train_dataset, num_novel_class_per_session):
    if dataset_name == "cifar100":
        return len(np.unique(online_session_train_dataset.novel_unlabelled_dataset.targets))
    elif dataset_name == "tiny_imagenet":
        novel_cls_labels = [t for _, (p, t) in enumerate(online_session_train_dataset.novel_unlabelled_dataset.data)]
        return len(np.unique(novel_cls_labels))
    elif dataset_name == "aircraft":
        novel_cls_labels = [t for _, (p, t) in enumerate(online_session_train_dataset.novel_unlabelled_dataset.samples)]
        return len(np.unique(novel_cls_labels))
    elif dataset_name == "scars":
        return len(np.unique(online_session_train_dataset.novel_unlabelled_dataset.target))
    else:
        return num_novel_class_per_session * (session_idx0 + 1)


@torch.no_grad()
def evaluate_online(model, test_loader, args, epoch=0, save_name="Test ACC"):
    model.eval()
    preds, targets = [], []
    mask_hard = np.array([])
    mask_soft = np.array([])

    device = args.device

    for batch_idx, (images, label, _) in enumerate(tqdm(test_loader)):
        if batch_idx == 0:
            actual_image_size = tuple(images.shape[-2:])
            expected_image_size = (args.image_size, args.image_size)
            if actual_image_size != expected_image_size:
                raise ValueError(
                    f"Test input size mismatch: expected {expected_image_size}, "
                    f"found {actual_image_size}"
                )
            print(f"[Test transform verified] input_size={actual_image_size}")

        images = images.to(device, non_blocking=True)
        _, logits = model(images)
        if logits.shape[1] != args.mlp_out_dim_cur:
            raise ValueError(
                f"Model output dimension mismatch: expected {args.mlp_out_dim_cur}, "
                f"found {logits.shape[1]}"
            )
        preds.append(logits.argmax(1).cpu().numpy())
        targets.append(label.cpu().numpy())

        mask_hard = np.append(
            mask_hard,
            np.array([True if x.item() in range(len(args.train_classes)) else False for x in label])
        )
        mask_soft = np.append(
            mask_soft,
            np.array([True if x.item() in range(args.num_seen_classes) else False for x in label])
        )

        if (batch_idx + 1) % args.print_freq == 0:
            print(f"[Eval] processed {batch_idx + 1}/{len(test_loader)} batches")

    preds = np.concatenate(preds)
    targets = np.concatenate(targets)
    expected_targets = np.arange(args.mlp_out_dim_cur)
    actual_targets = np.unique(targets)
    if not np.array_equal(actual_targets, expected_targets):
        raise ValueError(
            f"Session test labels do not match the current classifier head. "
            f"Expected labels: {expected_targets.tolist()}; "
            f"actual labels: {actual_targets.tolist()}"
        )
    print(
        f"[Session data verified] samples={len(targets)}, "
        f"classes={len(actual_targets)}, label_range=[{actual_targets.min()}, {actual_targets.max()}]"
    )

    all_acc, old_acc, new_acc = log_accs_from_preds(
        y_true=targets,
        y_pred=preds,
        mask=mask_hard,
        T=epoch,
        eval_funcs=args.eval_funcs,
        save_name=save_name,
        args=args,
    )

    all_acc_soft, seen_acc, unseen_acc = log_accs_from_preds(
        y_true=targets,
        y_pred=preds,
        mask=mask_soft,
        T=epoch,
        eval_funcs=args.eval_funcs,
        save_name=save_name,
        args=args,
    )

    return {
        "all_hard": float(all_acc),
        "old_hard": float(old_acc),
        "new_hard": float(new_acc),
        "all_soft": float(all_acc_soft),
        "seen_soft": float(seen_acc),
        "unseen_soft": float(unseen_acc),
    }


def main():
    parser = build_parser()
    args = parser.parse_args()

    args.device = torch.device(args.gpu if torch.cuda.is_available() else "cpu")
    args.feat_dim = 768
    args.crop_pct = 0.875
    args.interpolation = 3

    if args.weights_dir is None:
        args.weights_dir = os.path.join(args.exp_dir, "checkpoints")
    if args.online_dict_path is None:
        args.online_dict_path = os.path.join(args.exp_dir, "online_dataset_dict.txt")
    if args.output_file is None:
        args.output_file = os.path.join(args.exp_dir, "test_results.txt")

    if args.shuffle_classes == 1:
        args.shuffle_classes = True
    else:
        args.shuffle_classes = False

    # get class splits and related info
    args = get_class_splits(args)
    # Goal_train.py always overrides the dataset-native resolution and trains
    # the ViT with 224x224 inputs after get_class_splits().
    args.image_size = 224
    args.num_labeled_classes = len(args.train_classes)
    args.num_unlabeled_classes = len(args.unlabeled_classes)

    split_info = parse_online_dataset_dict(args.online_dict_path)
    load_split_info_into_args(args, split_info)
    print("=" * 80)
    print(f"exp_dir                    : {args.exp_dir}")
    print(f"weights_dir                : {args.weights_dir}")
    print(f"online_dict_path           : {args.online_dict_path}")
    print(f"dataset_name               : {args.dataset_name}")
    print(f"image_size                 : {args.image_size} (matches Goal_train.py)")
    print(f"num_labeled_classes        : {args.num_labeled_classes}")
    print(f"num_unlabeled_classes      : {args.num_unlabeled_classes}")
    print(f"num_novel_class_per_session: {args.num_novel_class_per_session}")
    print(f"online_novel_unseen_num    : {args.online_novel_unseen_num}")
    print(f"online_old_seen_num        : {args.online_old_seen_num}")
    print(f"online_novel_seen_num      : {args.online_novel_seen_num}")
    print("=" * 80)

    train_transform, test_transform = get_transform(args.transform, image_size=args.image_size, args=args)
    train_transform = ContrastiveLearningViewGenerator(base_transform=train_transform, n_views=2)

    (
        _offline_session_train_dataset,
        _offline_session_test_dataset,
        online_session_train_dataset_list,
        online_session_test_dataset_list,
        _datasets,
        _dataset_split_config_dict,
        novel_targets_shuffle_rebuilt,
    ) = get_datasets(args.dataset_name, train_transform, test_transform, args)
    if len(online_session_train_dataset_list) != args.continual_session_num:
        raise ValueError(
            f"Expected {args.continual_session_num} online train sessions, "
            f"found {len(online_session_train_dataset_list)}"
        )
    if len(online_session_test_dataset_list) != args.continual_session_num:
        raise ValueError(
            f"Expected {args.continual_session_num} online test sessions, "
            f"found {len(online_session_test_dataset_list)}"
        )

    if split_info is not None and split_info["novel_targets_shuffle"] is not None:
        same = list(novel_targets_shuffle_rebuilt) == list(split_info["novel_targets_shuffle"])
        if same:
            print("=" * 80)
            print("Novel class order was loaded directly from online_dataset_dict.txt.")
            print("No issues found!")
            print("=" * 80)
        else:
            raise ValueError(
                "Novel class order does not match training. "
                f"Rebuilt: {list(novel_targets_shuffle_rebuilt)}; "
                f"saved: {list(split_info['novel_targets_shuffle'])}"
            )

    sessions = list(range(1, args.continual_session_num + 1)) if args.session == -1 else [args.session]
    validate_checkpoint_files(args.weights_dir, sessions)

    all_lines = []
    all_metrics = []
    for session in sessions:
        session_idx0 = session - 1
        if session_idx0 < 0 or session_idx0 >= args.continual_session_num:
            raise ValueError(f"Invalid session={session}, must be in [1, {args.continual_session_num}]")

        online_session_train_dataset = online_session_train_dataset_list[session_idx0]
        online_session_test_dataset = online_session_test_dataset_list[session_idx0]

        args.num_seen_classes = args.num_labeled_classes + args.num_novel_class_per_session * session_idx0
        args.num_cur_novel_classes = infer_num_cur_novel_classes(
            session_idx0=session_idx0,
            dataset_name=args.dataset_name,
            online_session_train_dataset=online_session_train_dataset,
            num_novel_class_per_session=args.num_novel_class_per_session,
        )
        expected_cur_novel_classes = args.num_novel_class_per_session * session
        if args.num_cur_novel_classes != expected_cur_novel_classes:
            raise ValueError(
                f"Session-{session} accumulated novel class count mismatch: "
                f"expected {expected_cur_novel_classes}, found {args.num_cur_novel_classes}"
            )
        args.mlp_out_dim_cur = args.num_labeled_classes + args.num_cur_novel_classes

        test_loader = DataLoader(
            online_session_test_dataset,
            num_workers=args.num_workers_test,
            batch_size=args.batch_size,
            shuffle=False,
            pin_memory=False,
        )

        model = build_model(args.mlp_out_dim_cur, args.device)

        if args.ckpt_mode == "best":
            ckpt_path = os.path.join(args.weights_dir, f"model_session-{session}_best.pt")
        else:
            ckpt_path = os.path.join(args.weights_dir, f"model_session-{session}.pt")

        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        print("\n" + "-" * 80)
        print(f"Session-{session}")
        print(f"num_seen_classes     : {args.num_seen_classes}")
        print(f"num_cur_novel_classes: {args.num_cur_novel_classes}")
        print(f"head_out_dim         : {args.mlp_out_dim_cur}")
        print(f"ckpt                 : {ckpt_path}")

        ckpt = load_checkpoint_verified(
            model=model,
            ckpt_path=ckpt_path,
            expected_num_classes=args.mlp_out_dim_cur,
        )
        model = model.to(args.device)

        metrics = evaluate_online(model, test_loader, args, epoch=session, save_name=f"Session-{session} Test")
        line = (
            f"Session-{session}: "
            f"All(Hard)={metrics['all_hard']:.4f} "
            f"Old={metrics['old_hard']:.4f} "
            f"New={metrics['new_hard']:.4f} | "
            f"All(Soft)={metrics['all_soft']:.4f} "
            f"Seen={metrics['seen_soft']:.4f} "
            f"Unseen={metrics['unseen_soft']:.4f}"
        )
        print(line)
        all_lines.append(line)
        all_metrics.append(metrics)

    if len(sessions) == args.continual_session_num:
        average_metrics = {
            key: float(np.mean([metrics[key] for metrics in all_metrics]))
            for key in all_metrics[0]
        }
        average_line = (
            f"Average over {len(sessions)} sessions: "
            f"All(Hard)={average_metrics['all_hard']:.4f} "
            f"Old={average_metrics['old_hard']:.4f} "
            f"New={average_metrics['new_hard']:.4f} | "
            f"All(Soft)={average_metrics['all_soft']:.4f} "
            f"Seen={average_metrics['seen_soft']:.4f} "
            f"Unseen={average_metrics['unseen_soft']:.4f}"
        )
        print(average_line)
        all_lines.append(average_line)

    output_parent = os.path.dirname(os.path.abspath(args.output_file))
    os.makedirs(output_parent, exist_ok=True)
    with open(args.output_file, "w", encoding="utf-8") as f:
        f.write("=" * 80 + "\n")
        f.write("GOAL Online Incremental Evaluation Results\n")
        f.write('Tested on sessions: ' + ", ".join([f"Session-{s}" for s in sessions]) + "\n")
        f.write(f"Dataset: {args.dataset_name}\n")
        f.write(f"Novel targets shuffle order: {list(novel_targets_shuffle_rebuilt)}\n")
        f.write("\n".join(all_lines) + "\n")
        f.write("=" * 80 + "\n\n")

    print("\nSaved results to:", args.output_file)


if __name__ == "__main__":
    main()
