"""
Argument parser for run.py
Loads defaults from evolve_config.yaml, CLI args override yaml values.
"""
import argparse
import os
from pathlib import Path

import yaml


def load_yaml_config(config_path: str = None) -> dict:
    """Load evolve_config.yaml with defaults."""
    if config_path is None:
        # Default path relative to this file
        config_path = Path(__file__).parent.parent.parent / "config" / "evolve_config.yaml"

    if not os.path.exists(config_path):
        return {}

    with open(config_path, 'r') as f:
        return yaml.safe_load(f) or {}


def get_nested(d: dict, *keys, default=None):
    """Get nested dict value safely."""
    for k in keys:
        if not isinstance(d, dict):
            return default
        d = d.get(k, default)
        if d is None:
            return default
    return d


def create_parser(config: dict = None):
    """Create argument parser with yaml defaults."""
    if config is None:
        config = load_yaml_config()

    parser = argparse.ArgumentParser(description="Self-Evolve for SQL Generation")

    # Config file override
    parser.add_argument("--config", type=str, default=None,
                       help="Path to evolve_config.yaml (overrides default)")

    # Model and dataset
    parser.add_argument("--model", type=str, default=get_nested(config, 'model', 'path'),
                       help="Model name or path")
    parser.add_argument("--critic-model", type=str,
                       default=get_nested(config, 'model', 'critic_path'),
                       help="Separate critic model (if different from --model)")
    parser.add_argument("--dataset", type=str,
                       default=get_nested(config, 'dataset', 'name', default='bird'),
                       choices=["spider-dev", "spider-test", "bird", "synsql"])
    parser.add_argument("--split", type=str,
                       default=get_nested(config, 'dataset', 'split', default='dev'),
                       choices=["dev", "test"])
    parser.add_argument("--data-dir", type=str,
                       default=get_nested(config, 'dataset', 'data_dir'))
    parser.add_argument("--database-path", type=str,
                       default=get_nested(config, 'dataset', 'database_path'))
    parser.add_argument("--limit", type=int,
                       default=get_nested(config, 'dataset', 'limit'))

    # Data sharding
    parser.add_argument("--shard-id", type=int,
                       default=get_nested(config, 'sharding', 'shard_id'))
    parser.add_argument("--num-shards", type=int,
                       default=get_nested(config, 'sharding', 'num_shards'))

    # Resume
    parser.add_argument("--resume", action="store_true",
                       default=get_nested(config, 'control', 'resume', default=False))

    # Output (required via CLI)
    parser.add_argument("--output", type=str, required=True, help="Output directory")

    # Method selection
    parser.add_argument("--method", type=str,
                       default=get_nested(config, 'evolve', 'method', default='lineage'),
                       choices=["single", "iteration", "lineage"])

    # Self-evolve hyperparameters
    parser.add_argument("--K", type=int,
                       default=get_nested(config, 'evolve', 'K', default=8))
    parser.add_argument("--M", type=int,
                       default=get_nested(config, 'evolve', 'M', default=4))
    parser.add_argument("--M-list", type=str,
                       default=get_nested(config, 'evolve', 'M_list'))
    parser.add_argument("--T", type=int,
                       default=get_nested(config, 'evolve', 'T', default=5))

    # Generation parameters
    parser.add_argument("--temperature", type=float,
                       default=get_nested(config, 'generation', 'temperature', default=1.0))
    parser.add_argument("--max-tokens", type=int,
                       default=get_nested(config, 'generation', 'max_tokens', default=2048))

    # Model parameters
    parser.add_argument("--tp-size", type=int,
                       default=get_nested(config, 'model', 'tp_size', default=4))
    parser.add_argument("--dtype", type=str,
                       default=get_nested(config, 'model', 'dtype', default='bfloat16'))
    parser.add_argument("--seed", type=int,
                       default=get_nested(config, 'model', 'seed', default=42))

    # SQL execution
    parser.add_argument("--num-workers", type=int,
                       default=get_nested(config, 'execution', 'num_workers', default=32))
    parser.add_argument("--sql-timeout", type=int,
                       default=get_nested(config, 'execution', 'sql_timeout', default=30))

    # Iteration-evolve specific
    parser.add_argument("--prompt-style", type=str,
                       default=get_nested(config, 'iteration', 'prompt_style', default='exec'),
                       choices=["rsa", "exec"])
    parser.add_argument("--markovian", action="store_true",
                       default=get_nested(config, 'iteration', 'markovian', default=False))

    # Lineage-evolve specific
    parser.add_argument("--use-verifier", action="store_true",
                       default=get_nested(config, 'lineage', 'use_verifier', default=True))
    parser.add_argument("--no-verifier", action="store_false", dest="use_verifier")
    parser.add_argument("--verifier-temperature", type=float,
                       default=get_nested(config, 'lineage', 'verifier_temperature', default=0.3))
    parser.add_argument("--verifier-max-tokens", type=int,
                       default=get_nested(config, 'lineage', 'verifier_max_tokens', default=2048))
    parser.add_argument("--consistency-threshold", type=float,
                       default=get_nested(config, 'consistency', 'consistency_threshold', default=0.9))
    parser.add_argument("--valid-ratio-threshold", type=float,
                       default=get_nested(config, 'consistency', 'valid_ratio_threshold', default=0.9))
    parser.add_argument("--no-skip-consistent", action="store_true",
                       default=get_nested(config, 'lineage', 'no_skip_consistent', default=False))
    parser.add_argument("--force-evolve", action="store_true",
                       default=get_nested(config, 'lineage', 'force_evolve', default=False))
    parser.add_argument("--none-supplement-ratio", type=float,
                       default=get_nested(config, 'lineage', 'none_supplement_ratio', default=0.5))
    parser.add_argument("--max-candidates-per-target", type=int,
                       default=get_nested(config, 'lineage', 'max_candidates_per_target', default=4))
    parser.add_argument("--gamma", type=float,
                       default=get_nested(config, 'lineage', 'gamma', default=0.9))
    parser.add_argument("--consistency-weight", type=float,
                       default=get_nested(config, 'lineage', 'consistency_weight', default=0.6))
    parser.add_argument("--min-active-ratio", type=float,
                       default=get_nested(config, 'lineage', 'min_active_ratio', default=0.2))
    parser.add_argument("--ucb-kappa", type=float,
                       default=get_nested(config, 'lineage', 'ucb_kappa', default=1.0),
                       help="κ: UCB exploration coefficient (Eq. 9)")
    parser.add_argument("--consistency-conf-threshold", type=float,
                       default=get_nested(config, 'lineage', 'consistency_conf_threshold', default=5.0),
                       help="s0: min confidence for consistency count (Eq. 8)")

    # Selection (softmax sampling)
    parser.add_argument("--use-linear-decay", action="store_true",
                       default=get_nested(config, 'selection', 'softmax_use_linear_decay', default=True))
    parser.add_argument("--temperature-start", type=float,
                       default=get_nested(config, 'selection', 'softmax_temperature_start', default=10.0))
    parser.add_argument("--temperature-end", type=float,
                       default=get_nested(config, 'selection', 'softmax_temperature_end', default=2.5))
    parser.add_argument("--temperature-default", type=float,
                       default=get_nested(config, 'selection', 'softmax_temperature_default', default=1.0))
    parser.add_argument("--score-offset", type=float,
                       default=get_nested(config, 'selection', 'softmax_score_offset', default=0.1))

    # Verification SQL
    parser.add_argument("--use-verification", action="store_true",
                       default=get_nested(config, 'verification', 'enabled', default=False))
    parser.add_argument("--verification-top-k", type=int,
                       default=get_nested(config, 'verification', 'top_k', default=4))
    parser.add_argument("--verification-temperature", type=float,
                       default=get_nested(config, 'verification', 'temperature', default=0.3))

    # Experience mode (adaptive features for lineage)
    parser.add_argument("--use-experience", action="store_true",
                       default=get_nested(config, 'experience', 'use_experience', default=False),
                       help="Enable experience accumulation and adaptive routing for lineage method")
    parser.add_argument("--experience-top-k", type=int,
                       default=get_nested(config, 'experience', 'experience_top_k', default=3),
                       help="Max experience entries in aggregation prompt")

    # Debug
    parser.add_argument("--debug", action="store_true",
                       default=get_nested(config, 'control', 'debug', default=False))

    # Control options
    parser.add_argument("--skip-inference", action="store_true",
                       default=get_nested(config, 'control', 'skip_inference', default=False))
    parser.add_argument("--inference-only", action="store_true",
                       default=get_nested(config, 'control', 'inference_only', default=False))
    parser.add_argument("--eval-only", action="store_true",
                       default=get_nested(config, 'control', 'eval_only', default=False))

    # Evaluation
    parser.add_argument("--eval", action="store_true",
                       default=get_nested(config, 'evaluation', 'enabled', default=True))
    parser.add_argument("--no-eval", action="store_false", dest="eval")
    parser.add_argument("--eval-K-values", type=str,
                       default=get_nested(config, 'evaluation', 'K_values', default='4,8,16'))

    return parser


def parse_args():
    """Parse arguments: yaml defaults + CLI overrides."""
    # First pass: check if --config is specified
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", type=str, default=None)
    pre_args, _ = pre_parser.parse_known_args()

    # Load config
    config = load_yaml_config(pre_args.config)

    # Full parse with config defaults
    parser = create_parser(config)
    args = parser.parse_args()

    # Verbose mode
    args.verbose = args.debug

    # Auto-detect data directories
    if args.data_dir is None:
        if args.dataset in ['spider-dev', 'spider-test']:
            args.data_dir = 'data/Spider'
        elif args.dataset == 'bird':
            args.data_dir = 'data/BIRD'
        elif args.dataset == 'synsql':
            args.data_dir = 'data/SynSQL-2.5M'

    return args
