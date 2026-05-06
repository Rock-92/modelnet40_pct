#!/usr/bin/env python
"""PCT baseline for ModelNet40 point-cloud classification with Jittor.

Input data:
    train_points.npy: (9843, 2048, 3), float32
    train_labels.npy: (9843,), int32/int64
    test_points.npy:  (2468, 2048, 3), float32

The model expects point tensors shaped (B, 3, N) and outputs logits shaped
(B, 40). The submission output is a JSON dict mapping sample id strings to
integer class ids.
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import jittor as jt
import yaml
from jittor import nn
from jittor.dataset import Dataset


class ModelNet40Dataset(Dataset):
    """Load preprocessed ModelNet40 point clouds from npy files.

    Args:
        data_dir: Directory containing train/test npy files.
        split: Either "train" or "test".
        n_points: Number of points sampled from each cached 2048-point cloud.
        augment: Whether to apply train-time point-cloud augmentation.
        indices: Optional subset of sample ids, used for train/val splitting.
    """

    def __init__(self, data_dir="./data", split="train", n_points=1024,
                 augment=False, batch_size=32, shuffle=False, num_workers=0,
                 indices=None):
        super().__init__(batch_size=batch_size, shuffle=shuffle,
                         num_workers=num_workers)
        self.n_points = n_points
        self.augment = augment
        self.split = split

        pts_path = os.path.join(data_dir, f"{split}_points.npy")
        if not os.path.exists(pts_path):
            raise FileNotFoundError(
                f"Missing {pts_path}. Put ModelNet40 npy files under {data_dir}."
            )
        self.point_clouds = np.load(pts_path)
        self.n_cached = self.point_clouds.shape[1]

        if split == "train":
            lbl_path = os.path.join(data_dir, "train_labels.npy")
            if not os.path.exists(lbl_path):
                raise FileNotFoundError(
                    f"Missing {lbl_path}. Put train_labels.npy under {data_dir}."
                )
            self.labels = np.load(lbl_path)
        else:
            self.labels = None

        if indices is None:
            self.sample_indices = np.arange(len(self.point_clouds), dtype=np.int64)
        else:
            self.sample_indices = np.asarray(indices, dtype=np.int64)

        self.total_len = len(self.sample_indices)
        self.set_attrs(total_len=self.total_len)

    def __getitem__(self, idx):
        sample_idx = int(self.sample_indices[idx])
        points = self.point_clouds[sample_idx]
        replace = self.n_cached < self.n_points
        choice = np.random.choice(self.n_cached, self.n_points, replace=replace)
        points = points[choice].copy()

        if self.augment:
            points = augment_point_cloud(points)

        points = points.astype(np.float32)
        if self.labels is not None:
            return points, int(self.labels[sample_idx])
        return points, sample_idx


def augment_point_cloud(points):
    """Apply simple geometric augmentation to one point cloud.

    Args:
        points: NumPy array shaped (N, 3).

    Returns:
        Augmented NumPy array shaped (N, 3).
    """
    theta = np.random.uniform(0, 2 * np.pi)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    rotation = np.array([
        [cos_t, 0, sin_t],
        [0, 1, 0],
        [-sin_t, 0, cos_t],
    ], dtype=np.float32)
    points = points @ rotation.T
    scale = np.random.uniform(0.8, 1.25)
    shift = np.random.uniform(-0.1, 0.1, size=(1, 3))
    jitter = np.clip(0.01 * np.random.randn(*points.shape), -0.05, 0.05)
    points = points * scale + shift + jitter
    np.random.shuffle(points)
    return points


class SALayer(nn.Module):
    """Self-attention layer used by PCT.

    Input and output tensors are shaped (B, C, N), where N is the number of
    sampled points and C is the feature-channel count.
    """

    def __init__(self, channels):
        super().__init__()
        self.q_conv = nn.Conv1d(channels, channels // 4, 1, bias=False)
        self.k_conv = nn.Conv1d(channels, channels // 4, 1, bias=False)
        self.q_conv.weight = self.k_conv.weight
        self.v_conv = nn.Conv1d(channels, channels, 1)
        self.trans_conv = nn.Conv1d(channels, channels, 1)
        self.after_norm = nn.BatchNorm1d(channels)
        self.act = nn.ReLU()
        self.softmax = nn.Softmax(dim=-1)

    def execute(self, x):
        x_q = self.q_conv(x).permute(0, 2, 1)
        x_k = self.k_conv(x)
        x_v = self.v_conv(x)
        energy = jt.nn.bmm(x_q, x_k)
        attention = self.softmax(energy)
        attention = attention / (1e-9 + attention.sum(dim=1, keepdims=True))
        x_r = jt.nn.bmm(x_v, attention)
        x_r = self.act(self.after_norm(self.trans_conv(x - x_r)))
        return x + x_r


class PCT(nn.Module):
    """Point Cloud Transformer classifier for ModelNet40.

    Args:
        num_classes: Number of target classes.

    Input:
        Jittor Var shaped (B, 3, N).

    Output:
        Logits shaped (B, num_classes).
    """

    def __init__(self, num_classes=40):
        super().__init__()
        self.conv1 = nn.Conv1d(3, 128, 1, bias=False)
        self.conv2 = nn.Conv1d(128, 128, 1, bias=False)
        self.bn1 = nn.BatchNorm1d(128)
        self.bn2 = nn.BatchNorm1d(128)

        self.sa1 = SALayer(128)
        self.sa2 = SALayer(128)
        self.sa3 = SALayer(128)
        self.sa4 = SALayer(128)

        self.conv_fuse = nn.Sequential(
            nn.Conv1d(512, 1024, 1, bias=False),
            nn.BatchNorm1d(1024),
            nn.LeakyReLU(scale=0.2),
        )

        self.fc1 = nn.Linear(1024, 512, bias=False)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, num_classes)
        self.bn_fc1 = nn.BatchNorm1d(512)
        self.bn_fc2 = nn.BatchNorm1d(256)
        self.dp1 = nn.Dropout(p=0.5)
        self.dp2 = nn.Dropout(p=0.5)

    def execute(self, x):
        x = nn.relu(self.bn1(self.conv1(x)))
        x = nn.relu(self.bn2(self.conv2(x)))

        x1 = self.sa1(x)
        x2 = self.sa2(x1)
        x3 = self.sa3(x2)
        x4 = self.sa4(x3)

        x = jt.concat([x1, x2, x3, x4], dim=1)
        x = self.conv_fuse(x)
        x = jt.max(x, dim=2)

        x = nn.relu(self.bn_fc1(self.fc1(x)))
        x = self.dp1(x)
        x = nn.relu(self.bn_fc2(self.fc2(x)))
        x = self.dp2(x)
        return self.fc3(x)


class CosineAnnealingLR:
    """Small cosine learning-rate scheduler for Jittor optimizers."""

    def __init__(self, optimizer, t_max, eta_min=1e-5):
        self.optimizer = optimizer
        self.t_max = max(int(t_max), 1)
        self.eta_min = eta_min
        self.base_lr = optimizer.lr
        self.current_epoch = 0

    def step(self):
        self.current_epoch += 1
        lr = self.eta_min + (self.base_lr - self.eta_min) * (
            1 + math.cos(math.pi * self.current_epoch / self.t_max)
        ) / 2
        self.optimizer.lr = lr
        return lr


def train_one_epoch(model, train_loader, optimizer, epoch, log_interval=20):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    start_time = time.time()

    for batch_idx, (points, labels) in enumerate(train_loader):
        points = jt.array(points).permute(0, 2, 1)
        labels = jt.array(labels).reshape(-1)

        logits = model(points)
        loss = nn.cross_entropy_loss(logits, labels)
        optimizer.step(loss)

        preds = logits.argmax(dim=1)[0]
        total_correct += (preds == labels).sum().item()
        total_count += labels.shape[0]
        total_loss += loss.item() * labels.shape[0]

        if (batch_idx + 1) % log_interval == 0:
            print(
                f"  Epoch [{epoch}] Batch [{batch_idx + 1}] "
                f"Loss: {total_loss / total_count:.4f}  "
                f"Acc: {total_correct / total_count * 100:.2f}%  "
                f"Time: {time.time() - start_time:.1f}s"
            )

    return total_loss / total_count, total_correct / total_count * 100


def evaluate(model, data_loader):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_count = 0

    with jt.no_grad():
        for points, labels in data_loader:
            points = jt.array(points).permute(0, 2, 1)
            labels = jt.array(labels).reshape(-1)
            logits = model(points)
            loss = nn.cross_entropy_loss(logits, labels)
            preds = logits.argmax(dim=1)[0]

            total_correct += (preds == labels).sum().item()
            total_count += labels.shape[0]
            total_loss += loss.item() * labels.shape[0]

    return total_loss / total_count, total_correct / total_count * 100


def predict(model, test_loader):
    """Predict test labels and return {sample_id: class_id}."""
    model.eval()
    results = {}

    with jt.no_grad():
        for points, indices in test_loader:
            points = jt.array(points).permute(0, 2, 1)
            indices = jt.array(indices).reshape(-1)
            logits = model(points)
            preds = logits.argmax(dim=1)[0]

            for i in range(preds.shape[0]):
                results[str(int(indices[i].item()))] = int(preds[i].item())

    return results


def make_train_val_indices(n_samples, val_ratio, seed):
    indices = np.arange(n_samples, dtype=np.int64)
    rng = np.random.default_rng(seed)
    rng.shuffle(indices)
    n_val = int(round(n_samples * val_ratio))
    if n_val <= 0:
        return indices, None
    return indices[n_val:], indices[:n_val]


def build_optimizer(model, args):
    if args.optimizer == "sgd":
        return nn.SGD(
            model.parameters(),
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )
    if args.optimizer == "adam":
        return nn.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if args.optimizer == "adamw":
        return nn.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    raise ValueError(f"Unsupported optimizer: {args.optimizer}")


def save_run_metadata(args):
    output_paths = [Path(args.model_path), Path(args.output)]
    output_dir = output_paths[0].parent if output_paths[0].parent != Path("") else Path(".")
    output_dir.mkdir(parents=True, exist_ok=True)
    for path in output_paths:
        if path.parent != Path(""):
            path.parent.mkdir(parents=True, exist_ok=True)

    config_path = output_dir / "config.json"
    command_path = output_dir / "command.txt"
    with config_path.open("w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)
    with command_path.open("w", encoding="utf-8") as f:
        f.write(" ".join([sys.executable] + sys.argv) + "\n")


def load_config(config_path):
    """Load training arguments from a YAML config file.

    Args:
        config_path: Path to a YAML file. Empty string disables config loading.

    Returns:
        A dictionary of default command-line values.
    """
    if not config_path:
        return {}
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Missing config file {path}. Create it or pass --config ''."
        )
    with path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}
    if not isinstance(config, dict):
        raise ValueError(f"Config file {path} must contain a YAML mapping.")
    return config


def config_value(config, key, default):
    return config[key] if key in config else default


def parse_args():
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", type=str, default="configs/default.yaml")
    config_args, _ = config_parser.parse_known_args()
    config = load_config(config_args.config)

    parser = argparse.ArgumentParser(parents=[config_parser])
    parser.add_argument("--mode", type=str, default=config_value(config, "mode", "train"),
                        choices=["train", "predict"])
    parser.add_argument("--data_dir", type=str,
                        default=config_value(config, "data_dir", "./data"))
    parser.add_argument("--n_points", type=int,
                        default=config_value(config, "n_points", 1024))
    parser.add_argument("--batch_size", type=int,
                        default=config_value(config, "batch_size", 8))
    parser.add_argument("--epochs", type=int,
                        default=config_value(config, "epochs", 200))
    parser.add_argument("--lr", type=float, default=config_value(config, "lr", 0.01))
    parser.add_argument("--optimizer", type=str,
                        default=config_value(config, "optimizer", "sgd"),
                        choices=["sgd", "adam", "adamw"])
    parser.add_argument("--momentum", type=float,
                        default=config_value(config, "momentum", 0.9))
    parser.add_argument("--weight_decay", type=float,
                        default=config_value(config, "weight_decay", 1e-4))
    parser.add_argument("--val_ratio", type=float,
                        default=config_value(config, "val_ratio", 0.1))
    parser.add_argument("--eval_interval", type=int,
                        default=config_value(config, "eval_interval", 1))
    parser.add_argument("--log_interval", type=int,
                        default=config_value(config, "log_interval", 300))
    parser.add_argument("--num_workers", type=int,
                        default=config_value(config, "num_workers", 0))
    parser.add_argument("--model_path", type=str,
                        default=config_value(config, "model_path", "outputs/pct_model.pkl"))
    parser.add_argument("--output", type=str,
                        default=config_value(config, "output", "outputs/result.json"))
    parser.add_argument("--use_cuda", type=int,
                        default=config_value(config, "use_cuda", 1))
    parser.add_argument("--no_predict", action="store_true",
                        default=bool(config_value(config, "no_predict", False)))
    parser.add_argument("--seed", type=int, default=config_value(config, "seed", 42))
    args = parser.parse_args()
    args.loaded_config = config
    return args

def run_competition():
    args = parse_args()
    np.random.seed(args.seed)
    jt.set_global_seed(args.seed)
    jt.flags.use_cuda = args.use_cuda
    save_run_metadata(args)

    print("=" * 60)
    print("ModelNet40 Classification - PCT Baseline")
    print(
        f"Points: {args.n_points}  Batch: {args.batch_size}  "
        f"Epochs: {args.epochs}  LR: {args.lr}  Optimizer: {args.optimizer}"
    )
    print("=" * 60)

    model = PCT(num_classes=40)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params / 1e6:.2f}M")

    if args.mode == "train":
        train_points_path = os.path.join(args.data_dir, "train_points.npy")
        if not os.path.exists(train_points_path):
            raise FileNotFoundError(
                f"Missing {train_points_path}. Put competition data under {args.data_dir}."
            )
        n_train_total = np.load(train_points_path, mmap_mode="r").shape[0]
        train_indices, val_indices = make_train_val_indices(
            n_train_total, args.val_ratio, args.seed
        )

        train_loader = ModelNet40Dataset(
            data_dir=args.data_dir,
            split="train",
            n_points=args.n_points,
            augment=True,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            indices=train_indices,
        )
        val_loader = None
        if val_indices is not None:
            val_loader = ModelNet40Dataset(
                data_dir=args.data_dir,
                split="train",
                n_points=args.n_points,
                augment=False,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                indices=val_indices,
            )

        print(f"Train: {train_loader.total_len} samples")
        if val_loader is not None:
            print(f"Val:   {val_loader.total_len} samples")

        optimizer = build_optimizer(model, args)
        scheduler = CosineAnnealingLR(optimizer, t_max=args.epochs)
        best_acc = -1.0

        for epoch in range(1, args.epochs + 1):
            start_time = time.time()
            train_loss, train_acc = train_one_epoch(
                model, train_loader, optimizer, epoch, args.log_interval
            )
            scheduler.step()
            msg = (
                f"Epoch [{epoch}/{args.epochs}]  "
                f"Loss: {train_loss:.4f}  Train Acc: {train_acc:.2f}%  "
                f"LR: {optimizer.lr:.6f}  Time: {time.time() - start_time:.1f}s"
            )

            if val_loader is not None and epoch % args.eval_interval == 0:
                val_loss, val_acc = evaluate(model, val_loader)
                msg += f"  Val Loss: {val_loss:.4f}  Val Acc: {val_acc:.2f}%"
                if val_acc > best_acc:
                    best_acc = val_acc
                    model.save(args.model_path)
                    msg += f"  [best saved: {args.model_path}]"
            print(msg)

        if val_loader is None:
            model.save(args.model_path)
            print(f"Model saved to {args.model_path}")
        else:
            print(f"Best validation accuracy: {best_acc:.2f}%")
            model.load(args.model_path)
            print(f"Loaded best model from {args.model_path}")

    else:
        if not os.path.exists(args.model_path):
            raise FileNotFoundError(
                f"Missing checkpoint {args.model_path}. Train first or set --model_path."
            )
        model.load(args.model_path)
        print(f"Loaded model from {args.model_path}")

    if not args.no_predict:
        test_loader = ModelNet40Dataset(
            data_dir=args.data_dir,
            split="test",
            n_points=args.n_points,
            augment=False,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )
        print(f"Test:  {test_loader.total_len} samples")
        print("Generating predictions on test set...")
        results = predict(model, test_loader)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"Saved {len(results)} predictions to {args.output}")
    print("Done!")


main = run_competition


if __name__ == "__main__":
    run_competition()

