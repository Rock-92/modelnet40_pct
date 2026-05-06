#!/usr/bin/env python
"""Inspect expected ModelNet40 npy files and print shapes/dtypes."""

import argparse
from pathlib import Path

import numpy as np


def describe(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Put the competition data under data/.")
    array = np.load(path, mmap_mode="r")
    print(f"{path.name}: shape={array.shape}, dtype={array.dtype}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    describe(args.data_dir / "train_points.npy")
    describe(args.data_dir / "train_labels.npy")
    describe(args.data_dir / "test_points.npy")


if __name__ == "__main__":
    main()
