#!/usr/bin/env python
"""Prepare the paper-style 70/30 MetaMathQA split from ModelScope."""

import argparse
import shutil
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Download/split swift/MetaMathQA for MegaTrain")
    parser.add_argument("--dataset", default="swift/MetaMathQA", help="ModelScope dataset id")
    parser.add_argument("--split", default="train", help="Source split from ModelScope")
    parser.add_argument("--output", required=True, help="Output root directory")
    parser.add_argument("--train-ratio", type=float, default=0.7, help="Training fraction")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic split seed")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite output directory")
    return parser.parse_args()


def main():
    args = parse_args()
    output = Path(args.output)
    train_dir = output / "train"
    test_dir = output / "test"

    if train_dir.exists() and test_dir.exists() and not args.overwrite:
        print(f"Split already exists at {output}")
        return
    if output.exists() and args.overwrite:
        shutil.rmtree(output)

    try:
        from modelscope.msdatasets import MsDataset
    except ImportError:
        from modelscope import MsDataset

    dataset = MsDataset.load(args.dataset, split=args.split)
    required = {"query", "response"}
    missing = required.difference(dataset.column_names)
    if missing:
        raise ValueError(f"Missing required columns {sorted(missing)}; available={dataset.column_names}")

    test_size = 1.0 - args.train_ratio
    split = dataset.train_test_split(test_size=test_size, seed=args.seed, shuffle=True)

    output.mkdir(parents=True, exist_ok=True)
    split["train"].save_to_disk(str(train_dir))
    split["test"].save_to_disk(str(test_dir))

    print(f"Saved train: {len(split['train'])} samples -> {train_dir}")
    print(f"Saved test: {len(split['test'])} samples -> {test_dir}")
    print(f"Columns: {dataset.column_names}")


if __name__ == "__main__":
    main()
