#!/usr/bin/env python
"""Prepare swift/MetaMathQA from ModelScope for MegaTrain SFT."""

import argparse
import shutil
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Download/save ModelScope MetaMathQA as a HF Arrow dataset")
    parser.add_argument("--dataset", default="swift/MetaMathQA", help="ModelScope dataset id")
    parser.add_argument("--split", default="train", help="Dataset split")
    parser.add_argument("--output", required=True, help="Output directory for datasets.save_to_disk")
    parser.add_argument("--limit", type=int, default=0, help="Optional sample limit for smoke tests")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite output directory if it exists")
    return parser.parse_args()


def main():
    args = parse_args()
    output = Path(args.output)

    if output.exists():
        if not args.overwrite:
            print(f"Dataset already exists at {output}")
            return
        shutil.rmtree(output)

    try:
        from modelscope.msdatasets import MsDataset
    except ImportError:
        from modelscope import MsDataset

    dataset = MsDataset.load(args.dataset, split=args.split)
    if args.limit and args.limit > 0:
        dataset = dataset.select(range(min(args.limit, len(dataset))))

    required = {"query", "response"}
    missing = required.difference(dataset.column_names)
    if missing:
        raise ValueError(f"Missing required columns {sorted(missing)}; available={dataset.column_names}")

    output.parent.mkdir(parents=True, exist_ok=True)
    dataset.save_to_disk(str(output))
    print(f"Saved {len(dataset)} samples to {output}")
    print(f"Columns: {dataset.column_names}")


if __name__ == "__main__":
    main()
