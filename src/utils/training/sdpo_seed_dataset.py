"""CLI wrapper for exporting the canonical SynSQL seed dataset for two-stage SDPO."""

from __future__ import annotations

import argparse
import json

from utils.training.sdpo_dataloader import (
    load_sdpo_seed_records,
    split_records,
    write_sdpo_seed_artifacts,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the canonical SynSQL seed dataset for two-stage SDPO.")
    parser.add_argument("--synsql-dir", default="data/SynSQL-2.5M", help="Directory containing SynSQL parquet files")
    parser.add_argument("--synsql-split", choices=["train", "test", "full"], default="full")
    parser.add_argument("--output-dir", required=True, help="Directory to write train/val JSONL and parquet files")
    parser.add_argument("--sample-size", type=int, default=5000, help="Number of SynSQL questions to sample")
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records, metadata = load_sdpo_seed_records(
        synsql_dir=args.synsql_dir,
        split=args.synsql_split,
        sample_size=args.sample_size,
        seed=args.seed,
    )
    train_records, val_records = split_records(records, val_ratio=args.val_ratio, seed=args.seed)

    meta = write_sdpo_seed_artifacts(
        output_dir=args.output_dir,
        train_records=train_records,
        val_records=val_records,
        metadata={
            **metadata,
            "val_ratio": args.val_ratio,
            "seed": args.seed,
        },
    )

    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
