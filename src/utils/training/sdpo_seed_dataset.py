"""CLI wrapper for exporting SDPO seed datasets for two-stage SDPO."""

from __future__ import annotations

import argparse
import json

from utils.training.sdpo_dataloader import (
    load_sdpo_seed_records,
    split_records,
    write_sdpo_seed_artifacts,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build an SDPO seed dataset for two-stage SDPO.")
    parser.add_argument("--dataset-source", choices=["synsql", "bird", "spider"], default="synsql")
    parser.add_argument("--data-dir", default=None, help="Dataset root directory for the selected source")
    parser.add_argument("--data-file", default=None, help="Optional explicit JSON file for BIRD/Spider")
    parser.add_argument("--database-dir", default=None, help="Optional explicit database root directory")
    parser.add_argument("--split", default=None, help="Dataset split. Defaults: synsql=full, bird=train, spider=train")
    parser.add_argument("--synsql-dir", default="data/SynSQL-2.5M", help="Legacy SynSQL root directory")
    parser.add_argument("--synsql-split", choices=["train", "test", "full"], default="full")
    parser.add_argument("--output-dir", required=True, help="Directory to write train/val JSONL and parquet files")
    parser.add_argument("--sample-size", type=int, default=5000, help="Number of questions to sample")
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    split = args.split
    data_dir = args.data_dir
    if args.dataset_source == "synsql":
        data_dir = data_dir or args.synsql_dir
        split = split or args.synsql_split

    records, metadata = load_sdpo_seed_records(
        dataset_source=args.dataset_source,
        data_dir=data_dir,
        split=split,
        sample_size=args.sample_size,
        seed=args.seed,
        data_file=args.data_file,
        database_dir=args.database_dir,
        synsql_dir=args.synsql_dir,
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
