"""
Argument parser for run.py
Loads defaults from evolve_config.yaml, CLI args override yaml values.
LLM sampling parameters (temperature, max_tokens) are read from llm_config.yaml.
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
        config = yaml.safe_load(f) or {}
    return normalize_config_aliases(config)


def normalize_config_aliases(config: dict) -> dict:
    """Ensure canonical config sections exist."""
    if not isinstance(config, dict):
        return {}

    config.setdefault('evolve', {})
    return config


def canonicalize_method_name(method: str) -> str:
    """Keep canonical method names unchanged."""
    return method


def get_nested(d: dict, *keys, default=None):
    """Get nested dict value safely."""
    for k in keys:
        if not isinstance(d, dict):
            return default
        d = d.get(k, default)
        if d is None:
            return default
    return d


def _normalize_optional_model_path(value):
    """Normalize optional model path values from config/env/CLI."""
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"none", "null", "sync", "same", "same-model"}:
        return None
    return text


def require_nested(d: dict, *keys):
    """Get a required nested config value, raising if it is absent."""
    value = get_nested(d, *keys, default=None)
    if value is None:
        path = ".".join(str(k) for k in keys)
        raise KeyError(f"Missing required config value: {path}")
    return value


def require_config_int(config: dict, *keys, env_name: str = None) -> int:
    """Read an integer from env override or required config value."""
    raw = os.environ.get(env_name) if env_name else None
    if raw is None:
        raw = require_nested(config, *keys)
    try:
        return int(raw)
    except Exception as exc:
        path = ".".join(str(k) for k in keys)
        source = env_name if raw is not None and env_name and os.environ.get(env_name) is not None else path
        raise ValueError(f"Expected integer for {source}, got {raw!r}") from exc


def require_config_float(config: dict, *keys, env_name: str = None) -> float:
    """Read a float from env override or required config value."""
    raw = os.environ.get(env_name) if env_name else None
    if raw is None:
        raw = require_nested(config, *keys)
    try:
        return float(raw)
    except Exception as exc:
        path = ".".join(str(k) for k in keys)
        source = env_name if raw is not None and env_name and os.environ.get(env_name) is not None else path
        raise ValueError(f"Expected float for {source}, got {raw!r}") from exc


def require_config_bool(config: dict, *keys, env_name: str = None) -> bool:
    """Read a boolean from env override or required config value."""
    raw = os.environ.get(env_name) if env_name else None
    if raw is None:
        raw = require_nested(config, *keys)
    if isinstance(raw, bool):
        return raw
    value = str(raw).strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    path = ".".join(str(k) for k in keys)
    source = env_name if raw is not None and env_name and os.environ.get(env_name) is not None else path
    raise ValueError(f"Expected boolean for {source}, got {raw!r}")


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
    parser.add_argument("--model-tag", type=str, default=None,
                       help="Optional model tag override used for logs/output naming")
    parser.add_argument("--critic-model", type=_normalize_optional_model_path,
                       default=_normalize_optional_model_path(
                           os.environ.get(
                               "TTS2_CRITIC_MODEL",
                               get_nested(config, 'model', 'critic_path'),
                           )
                       ),
                       help="Separate critic model (if different from --model)")
    parser.add_argument("--dataset", type=str,
                       default=get_nested(config, 'dataset', 'name', default='bird'),
                       choices=["spider-dev", "spider-test", "bird", "synsql"])
    parser.add_argument("--split", type=str,
                       default=get_nested(config, 'dataset', 'split', default='dev'),
                       choices=["dev", "test", "train", "full"])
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

    # Chunked processing (load model once, process N problems at a time)
    parser.add_argument("--chunk-size", type=int,
                       default=get_nested(config, 'sharding', 'chunk_size'),
                       help="Process dataset in chunks of this size (reduces memory, model loaded once)")

    # Resume from the post-elicit checkpoint state. This does not rerun round 0.
    parser.add_argument("--resume-from-elicit", "--resume", action="store_true",
                       dest="resume_from_elicit",
                       default=get_nested(
                           config, 'control', 'resume_from_elicit',
                           default=get_nested(config, 'control', 'resume', default=False),
                       ),
                       help="Load the elicit checkpoint and continue from iteration 1")

    # Output (required via CLI)
    parser.add_argument("--output", type=str, required=True, help="Output directory")

    # Runtime / training mode
    parser.add_argument("--training", action="store_true",
                       default=get_nested(config, 'control', 'training', default=False),
                       help="Enable training mode. Required for any teacher-side gold answer access.")
    parser.add_argument("--use-gold-answer-for-teacher", action="store_true",
                       default=get_nested(config, 'control', 'use_gold_answer_for_teacher', default=False),
                       help="Allow the teacher/critic to use gold SQL as hidden reference during training only")

    # Method selection
    parser.add_argument("--method", type=str,
                       default=get_nested(config, 'evolve', 'method', default='co-evolve'),
                       choices=["single", "self-evolve", "co-evolve"])

    # Self-evolve hyperparameters
    parser.add_argument("--K", type=int,
                       default=get_nested(config, 'evolve', 'K', default=8))
    parser.add_argument("--M", type=int,
                       default=get_nested(config, 'evolve', 'M', default=4))
    parser.add_argument("--M-list", type=str,
                       default=get_nested(config, 'evolve', 'M_list'))
    parser.add_argument("--T", type=int,
                       default=get_nested(config, 'evolve', 'T', default=5))

    # Model parameters
    parser.add_argument("--tp-size", type=int,
                       default=get_nested(config, 'model', 'tp_size', default=4))
    parser.add_argument("--dtype", type=str,
                       default=get_nested(config, 'model', 'dtype', default='bfloat16'))
    parser.add_argument("--seed", type=int,
                       default=get_nested(config, 'model', 'seed', default=42))
    parser.add_argument("--enable-thinking", type=lambda x: x.lower() == 'true',
                       default=None,
                       help="Enable thinking mode for Qwen models (true/false, overrides config)")

    # SQL execution
    parser.add_argument("--num-workers", type=int,
                       default=get_nested(config, 'execution', 'num_workers',
                                          default=get_nested(config, 'sql_execution', 'num_workers', default=32)))
    parser.add_argument("--sql-timeout", type=int,
                       default=get_nested(config, 'execution', 'sql_timeout',
                                          default=get_nested(config, 'sql_execution', 'timeout', default=30)))

    # Self-evolve specific
    parser.add_argument("--prompt-style", type=str,
                       default=get_nested(config, 'self_evolve', 'prompt_style', default='no_exec'),
                       choices=["no_exec", "exec"])
    parser.add_argument("--markovian", action="store_true",
                       default=get_nested(config, 'self_evolve', 'markovian', default=False))
    parser.add_argument("--selection-strategy", type=str,
                       default=get_nested(config, 'selection', 'uniform_strategy'),
                       choices=["random", "exec_first"])

    # Co-evolve specific
    parser.add_argument("--valid-ratio-threshold", type=float,
                       default=get_nested(config, 'consistency', 'valid_ratio_threshold', default=0.9))
    parser.add_argument("--consistency-threshold", type=float,
                       default=get_nested(config, 'consistency', 'consistency_threshold', default=0.9))
    parser.add_argument("--force-evolve", action="store_true",
                       default=get_nested(config, 'co_evolve', 'force_evolve', default=False))
    parser.add_argument("--min-rounds", type=int,
                       default=get_nested(config, 'co_evolve', 'min_rounds', default=0),
                       help="Minimum evolution rounds before problem-level early stop can trigger")
    parser.add_argument("--none-supplement-ratio", type=float,
                       default=get_nested(config, 'co_evolve', 'none_supplement_ratio', default=0.5))
    parser.add_argument("--max-candidates-per-target", type=int,
                       default=get_nested(config, 'co_evolve', 'max_candidates_per_target', default=4))
    parser.add_argument("--disable-group-critic", action="store_true",
                       default=not get_nested(config, 'co_evolve', 'use_group_critic', default=True),
                       help="Disable group critic and fall back to per-candidate critic calls")
    parser.add_argument("--group-critic-prompt", type=str,
                       default=get_nested(config, 'co_evolve', 'group_critic_prompt'),
                       choices=["1_score", "4_score"],
                       help="Group critic prompt variant: one scalar score or four rubric scores")
    parser.add_argument("--critic-output-checklist", action="store_true",
                       default=get_nested(config, 'co_evolve', 'critic_output_checklist', default=False),
                       help="Add a strict output-column/order checklist to critic prompts")
    parser.add_argument("--use-cluster-mode", action="store_true",
                       default=None,
                       help="Use cluster-based selection/aggregation (execution equivalence clustering)")
    parser.add_argument("--cluster-no-score", action="store_true",
                       default=False,
                       help="Use cluster elimination/ranking prompts and skip per-round numeric critic scoring")
    parser.add_argument("--gamma", type=float,
                       default=get_nested(config, 'co_evolve', 'gamma', default=0.9))
    parser.add_argument("--consistency-weight", type=float,
                       default=get_nested(config, 'co_evolve', 'consistency_weight'))
    parser.add_argument("--min-active-ratio", type=float,
                       default=get_nested(config, 'co_evolve', 'min_active_ratio', default=0.2))
    parser.add_argument("--tau", type=float,
                       default=get_nested(config, 'co_evolve', 'tau', default=5.0),
                       help="tau: min confidence for consistency count (Eq. 8)")
    parser.add_argument("--early-stop-tau", type=float,
                       default=get_nested(config, 'co_evolve', 'early_stop_tau', default=None),
                       help="Optional tau override used only by consistency-based early stop")
    parser.add_argument("--topk-tiebreak", type=str,
                       default=get_nested(config, 'selection', 'topk_tiebreak', default='newer'),
                       choices=["newer", "older", "shorter"],
                       help="Tie-break for utility-ranked top-K candidates")
    parser.add_argument("--new-candidate-utility-margin", type=float,
                       default=get_nested(config, 'selection', 'new_candidate_utility_margin', default=0.0),
                       help="Subtract this margin from candidates created after round 0 during final top-K ranking")
    parser.add_argument("--consistency-bonus-cap", type=float,
                       default=get_nested(config, 'co_evolve', 'consistency_bonus_cap', default=None),
                       help="Optional raw cap for consistency_bonus before applying consistency_weight")
    parser.add_argument("--consistency-bonus-require-tau-recipient", action="store_true",
                       default=get_nested(
                           config,
                           'co_evolve',
                           'consistency_bonus_require_tau_recipient',
                           default=False,
                       ),
                       help="Only award consistency bonus to candidates whose confidence is >= tau")

    # Reward model reranker
    pairwise_reward_config_for_arg = config.get('pairwise_reward')
    assert isinstance(pairwise_reward_config_for_arg, dict), (
        "Missing evolve_config.yaml field: pairwise_reward"
    )
    assert 'enabled' in pairwise_reward_config_for_arg, (
        "Missing evolve_config.yaml field: pairwise_reward.enabled"
    )
    parser.add_argument("--pairwise-reward", action="store_true",
                       default=bool(pairwise_reward_config_for_arg['enabled']),
                       help="Use a separate reward model to derive normalized utilities over valid candidates")

    # Selection (softmax sampling)
    parser.add_argument("--use-linear-decay", action="store_true",
                       default=get_nested(config, 'selection', 'softmax_use_linear_decay', default=False))
    parser.add_argument("--temperature-start", type=float,
                       default=get_nested(config, 'selection', 'softmax_temperature_start', default=1.0))
    parser.add_argument("--temperature-end", type=float,
                       default=get_nested(config, 'selection', 'softmax_temperature_end', default=1.0))
    parser.add_argument("--temperature-default", type=float,
                       default=get_nested(config, 'selection', 'softmax_temperature_default', default=1.0))
    parser.add_argument("--score-offset", type=float,
                       default=get_nested(config, 'selection', 'softmax_score_offset', default=1.0))

    # Verification SQL
    parser.add_argument("--use-verification", action="store_true",
                       default=get_nested(config, 'verification', 'enabled', default=False))
    parser.add_argument("--verification-top-k", type=int,
                       default=get_nested(config, 'verification', 'top_k', default=4))
    parser.add_argument("--verification-temperature", type=float,
                       default=get_nested(config, 'verification', 'temperature', default=0.3))

    # Experience mode (adaptive features for co-evolve)
    parser.add_argument("--use-experience", action="store_true",
                       default=get_nested(config, 'experience', 'use_experience', default=False),
                       help="Enable experience accumulation and adaptive routing for co-evolve")
    parser.add_argument("--experience-top-k", type=int,
                       default=get_nested(config, 'experience', 'experience_top_k', default=3),
                       help="Max experience entries in aggregation prompt")

    # Debug
    parser.add_argument("--debug", action="store_true",
                       default=get_nested(config, 'control', 'debug', default=False))

    # Log suffix (for machine-specific log directories)
    parser.add_argument("--log-suffix", type=str, default="",
                       help="Suffix appended to log directory path (e.g. 'machine1' or 'machine2')")
    parser.add_argument("--single-turn-log-root", action="store_true",
                       default=False,
                       help="Write self-evolve debug logs under logs/single_turn for single-turn ablations")

    # Control options
    parser.add_argument("--skip-inference", action="store_true",
                       default=get_nested(config, 'control', 'skip_inference', default=False))
    parser.add_argument("--inference-only", action="store_true",
                       default=get_nested(config, 'control', 'inference_only', default=False))
    parser.add_argument("--eval-only", action="store_true",
                       default=get_nested(config, 'control', 'eval_only', default=False))
    parser.add_argument("--best-of-k-rerank", action="store_true",
                       default=get_nested(config, 'evaluation', 'best_of_k_rerank'),
                       help="In eval-only mode, load the critic/model and compute greedy(bestofK)")

    # Evaluation
    parser.add_argument("--eval-K-values", type=str,
                       default=get_nested(config, 'evaluation', 'K_values'))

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
    args.critic_model = _normalize_optional_model_path(args.critic_model)

    # Verbose mode
    args.verbose = args.debug
    args.method = canonicalize_method_name(args.method)

    # Auto-detect data directories
    if args.data_dir is None:
        if args.dataset in ['spider-dev', 'spider-test']:
            args.data_dir = 'data/Spider'
        elif args.dataset == 'bird':
            args.data_dir = 'data/BIRD'
        elif args.dataset == 'synsql':
            args.data_dir = 'data/SynSQL-2.5M'

    # Auto-detect split from dataset name (spider-dev → dev, spider-test → test)
    if args.dataset == 'spider-test':
        args.split = 'test'
    elif args.dataset == 'spider-dev':
        args.split = 'dev'

    # Inject LLM sampling parameters from llm_config.yaml (single source of truth)
    from config import load_config as load_llm_config
    llm_config = load_llm_config()
    args.temperature = require_config_float(
        llm_config,
        'generation',
        'temperature',
        env_name='TTS2_GENERATION_TEMPERATURE',
    )
    args.max_tokens = llm_config['generation']['max_tokens']
    args.verifier_temperature = require_config_float(
        llm_config,
        'critic',
        'temperature',
        env_name='TTS2_CRITIC_TEMPERATURE',
    )
    args.verifier_max_tokens = llm_config['critic']['max_tokens']

    co_evolve_config = config.get('co_evolve')
    assert isinstance(co_evolve_config, dict), "Missing evolve_config.yaml field: co_evolve"
    for key in ('consistency_weight', 'add_consistency_bonus'):
        assert key in co_evolve_config, (
            f"Missing evolve_config.yaml field: co_evolve.{key}"
        )
    args.add_consistency_bonus = bool(co_evolve_config['add_consistency_bonus'])
    if args.early_stop_tau is None:
        args.early_stop_tau = args.tau

    if args.use_cluster_mode is None:
        if args.method == "self-evolve":
            args.use_cluster_mode = bool(get_nested(config, 'self_evolve', 'use_cluster_mode'))
        elif args.method == "co-evolve":
            args.use_cluster_mode = bool(get_nested(config, 'co_evolve', 'use_cluster_mode'))
        else:
            args.use_cluster_mode = False

    pairwise_reward_config = config.get('pairwise_reward')
    if args.pairwise_reward:
        assert isinstance(pairwise_reward_config, dict), (
            "Missing evolve_config.yaml field: pairwise_reward"
        )
        args.pairwise_reward_add_consistency_bonus = args.add_consistency_bonus
        args.pairwise_reward_consistency_weight = float(args.consistency_weight)
    else:
        args.pairwise_reward_add_consistency_bonus = False
        args.pairwise_reward_consistency_weight = float(args.consistency_weight)

    # Always-on flags (no longer CLI-configurable)
    args.eval = True
    args.use_verifier = True

    if args.use_gold_answer_for_teacher and not args.training:
        raise ValueError(
            "--use-gold-answer-for-teacher requires --training. "
            "Gold answer access is disabled for eval/inference runs."
        )

    args.use_group_critic = not args.disable_group_critic

    return args
