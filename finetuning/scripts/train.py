#!/usr/bin/env python3
"""
Unified Training Script for SQL Error Detector and Repairer

Uses LlamaFactory for training with LoRA.

Usage:
    # Train detector with SFT
    python finetuning/scripts/train.py --task detector --method sft

    # Train repairer with SFT
    python finetuning/scripts/train.py --task repairer --method sft

    # Train with custom config overrides
    python finetuning/scripts/train.py --task detector --method sft \
        --model /path/to/model \
        --output checkpoints/detector_v2 \
        --epochs 5

    # Train with DeepSpeed ZeRO-2
    python finetuning/scripts/train.py --task detector --method sft --deepspeed

    # Multi-GPU training (4 GPUs)
    python finetuning/scripts/train.py --task detector --method sft --num-gpus 4

    # Multi-GPU with DeepSpeed
    python finetuning/scripts/train.py --task detector --method sft --deepspeed --num-gpus 4
"""

import os
import sys
import argparse
import subprocess
import yaml
import tempfile
from pathlib import Path

# Project root
PROJECT_ROOT = Path(__file__).parent.parent.parent

# Config paths
CONFIG_DIR = PROJECT_ROOT / "finetuning" / "configs"
DEFAULT_CONFIGS = {
    ("detector", "sft"): CONFIG_DIR / "detector_sft.yaml",
    ("repairer", "sft"): CONFIG_DIR / "repairer_sft.yaml",
    # GRPO configs (to be added later)
    # ("detector", "grpo"): CONFIG_DIR / "detector_grpo.yaml",
    # ("repairer", "grpo"): CONFIG_DIR / "repairer_grpo.yaml",
}


def load_config(config_path: Path) -> dict:
    """Load YAML configuration file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def save_config(config: dict, config_path: Path):
    """Save configuration to YAML file."""
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)


def run_llamafactory_train(config_path: str, num_gpus: int = None):
    """Run LlamaFactory training."""

    # Change to project root directory
    os.chdir(PROJECT_ROOT)

    # Set up environment for multi-GPU
    env = os.environ.copy()
    if num_gpus and num_gpus > 1:
        env["FORCE_TORCHRUN"] = "1"
        env["NPROC_PER_NODE"] = str(num_gpus)
        env["MASTER_PORT"] = "29500"

    # Always use llamafactory-cli (it handles distributed internally)
    cmd = ["llamafactory-cli", "train", config_path]

    print("=" * 60)
    print("Starting LlamaFactory Training")
    print("=" * 60)
    print(f"Command: {' '.join(cmd)}")
    print(f"Config: {config_path}")
    if num_gpus and num_gpus > 1:
        print(f"Multi-GPU: {num_gpus} GPUs (FORCE_TORCHRUN=1)")
    print("=" * 60)

    # Run training
    result = subprocess.run(cmd, cwd=PROJECT_ROOT, env=env)

    if result.returncode != 0:
        print(f"Training failed with return code {result.returncode}")
        sys.exit(result.returncode)

    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Unified training script for SQL Detector/Repairer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Train detector with SFT
    python finetuning/scripts/train.py --task detector --method sft

    # Train repairer with SFT
    python finetuning/scripts/train.py --task repairer --method sft

    # Custom model and output
    python finetuning/scripts/train.py --task detector --method sft \\
        --model /path/to/model \\
        --output checkpoints/detector_v2

    # With DeepSpeed ZeRO-2
    python finetuning/scripts/train.py --task detector --method sft --deepspeed

    # Multi-GPU training
    python finetuning/scripts/train.py --task detector --method sft --num-gpus 4
        """
    )

    # Required arguments
    parser.add_argument("--task", type=str, required=True,
                        choices=["detector", "repairer"],
                        help="Task type: detector or repairer")
    parser.add_argument("--method", type=str, default="sft",
                        choices=["sft", "grpo"],
                        help="Training method: sft or grpo")

    # Config overrides
    parser.add_argument("--config", type=str, default=None,
                        help="Custom config file path (overrides default)")
    parser.add_argument("--model", type=str, default=None,
                        help="Override base model path")
    parser.add_argument("--output", type=str, default=None,
                        help="Override output directory")
    parser.add_argument("--dataset", type=str, default=None,
                        help="Override dataset name")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override number of training epochs")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Override per-device batch size")
    parser.add_argument("--lr", type=float, default=None,
                        help="Override learning rate")
    parser.add_argument("--lora-rank", type=int, default=None,
                        help="Override LoRA rank")
    parser.add_argument("--cutoff-len", type=int, default=None,
                        help="Override max sequence length")

    # Training options
    parser.add_argument("--deepspeed", action="store_true",
                        help="Enable DeepSpeed ZeRO-2 (adds deepspeed config to yaml)")
    parser.add_argument("--num-gpus", type=int, default=None,
                        help="Number of GPUs for multi-GPU training (uses torchrun)")
    parser.add_argument("--resume", type=str, default=None,
                        help="Resume training from checkpoint")

    args = parser.parse_args()

    # Get base config
    config_key = (args.task, args.method)
    if config_key not in DEFAULT_CONFIGS:
        print(f"Error: No default config for {args.task} + {args.method}")
        print(f"Available configs: {list(DEFAULT_CONFIGS.keys())}")
        sys.exit(1)

    config_path = args.config or DEFAULT_CONFIGS[config_key]
    config = load_config(config_path)

    # Apply overrides
    if args.model:
        config['model_name_or_path'] = args.model
    if args.output:
        config['output_dir'] = args.output
    if args.dataset:
        config['dataset'] = args.dataset
    if args.epochs:
        config['num_train_epochs'] = args.epochs
    if args.batch_size:
        config['per_device_train_batch_size'] = args.batch_size
    if args.lr:
        config['learning_rate'] = args.lr
    if args.lora_rank:
        config['lora_rank'] = args.lora_rank
    if args.cutoff_len:
        config['cutoff_len'] = args.cutoff_len
    if args.resume:
        config['resume_from_checkpoint'] = args.resume
    if args.deepspeed:
        config['deepspeed'] = str(CONFIG_DIR / "ds_zero2.json")

    # Create temporary config file with overrides
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
        temp_config_path = f.name

    try:
        # Print config summary
        print("\n" + "=" * 60)
        print("Training Configuration Summary")
        print("=" * 60)
        print(f"Task: {args.task}")
        print(f"Method: {args.method}")
        print(f"Model: {config.get('model_name_or_path', 'N/A')}")
        print(f"Dataset: {config.get('dataset', 'N/A')}")
        print(f"Output: {config.get('output_dir', 'N/A')}")
        print(f"Epochs: {config.get('num_train_epochs', 'N/A')}")
        print(f"Batch Size: {config.get('per_device_train_batch_size', 'N/A')}")
        print(f"Learning Rate: {config.get('learning_rate', 'N/A')}")
        print(f"LoRA Rank: {config.get('lora_rank', 'N/A')}")
        print(f"DeepSpeed: {'Enabled' if args.deepspeed else 'Disabled'}")
        print(f"Num GPUs: {args.num_gpus or 'auto'}")
        print("=" * 60 + "\n")

        # Run training
        run_llamafactory_train(temp_config_path, num_gpus=args.num_gpus)

    finally:
        # Cleanup temporary config
        os.unlink(temp_config_path)


if __name__ == "__main__":
    main()
