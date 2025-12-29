"""
Argument parser for run.py
"""
import argparse


def create_parser():
    """Create argument parser for self-evolve SQL generation."""
    parser = argparse.ArgumentParser(description="Self-Evolve for SQL Generation")

    # Model and dataset
    parser.add_argument("--model", type=str, required=True, help="Model name or path")
    parser.add_argument("--critic-model", type=str, default=None,
                       help="Separate critic model for scoring (if different from --model)")
    parser.add_argument("--dataset", type=str, default="spider-dev",
                       choices=["spider-dev", "spider-test", "bird", "synsql"])
    parser.add_argument("--split", type=str, default="dev", choices=["dev", "test"])
    parser.add_argument("--data-dir", type=str, default=None, help="Dataset directory")
    parser.add_argument("--database-path", type=str, default=None, help="Database path")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of samples")

    # Data sharding for parallel execution
    parser.add_argument("--shard-id", type=int, default=None,
                       help="Shard ID for data parallel (0-indexed). Use with --num-shards")
    parser.add_argument("--num-shards", type=int, default=None,
                       help="Total number of shards. Each shard processes 1/num_shards of data")

    # Resume
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint")

    # Output
    parser.add_argument("--output", type=str, required=True, help="Output directory")

    # Method selection
    parser.add_argument("--method", type=str, default="lineage",
                       choices=["single", "iteration", "lineage"],
                       help="Method: single=one-pass inference, "
                            "iteration=Markovian aggregation, "
                            "lineage=Critic-guided with LLM scoring (recommended)")

    # Self-evolve hyperparameters
    parser.add_argument("--K", type=int, default=8, help="Number of rollouts per iteration")
    parser.add_argument("--M", type=int, default=4, help="Number of samples for aggregation")
    parser.add_argument("--M-list", type=str, default=None,
                       help="Comma-separated list of M values to run in sequence (e.g., '1,2,4')")
    parser.add_argument("--T", type=int, default=5, help="Number of iterations")

    # Generation parameters
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=2048)

    # Model parameters
    parser.add_argument("--tp-size", type=int, default=4, help="Tensor parallel size")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--seed", type=int, default=42)

    # SQL execution parameters
    parser.add_argument("--num-workers", type=int, default=32,
                       help="Number of parallel workers for SQL execution (default: 32)")
    parser.add_argument("--sql-timeout", type=int, default=30,
                       help="Timeout per SQL query in seconds (default: 30)")

    # Iteration-evolve specific
    parser.add_argument("--prompt-style", type=str, default="exec",
                       choices=["rsa", "exec"],
                       help="[Iteration] Prompt style: rsa=no exec info (v1), exec=with exec info (v2)")
    parser.add_argument("--markovian", action="store_true", default=False,
                       help="[Iteration] Use Markovian aggregation (only last round). Default: full history")

    # Lineage-evolve specific
    parser.add_argument("--use-verifier", action="store_true", default=True,
                       help="[Lineage] Use LLM verifier for scoring (default: True)")
    parser.add_argument("--no-verifier", action="store_false", dest="use_verifier",
                       help="[Lineage] Disable LLM verifier")
    parser.add_argument("--consistency-threshold", type=float, default=None,
                       help="[Lineage] Consistency threshold for skipping evolution")
    parser.add_argument("--no-skip-consistent", action="store_true",
                       help="[Lineage] Don't skip evolution for consistent problems")
    parser.add_argument("--force-evolve", action="store_true", default=False,
                       help="[Lineage] Force evolution even when LLM selects NONE")
    parser.add_argument("--rollout-multiplier", type=int, default=1,
                       help="[Lineage] Over-generate N*K candidates when valid <= K//2")
    parser.add_argument("--gamma", type=float, default=0.9,
                       help="[Lineage] Decay factor for temporal score discount (0 < gamma <= 1, default 0.9)")
    parser.add_argument("--batch-size", type=int, default=20,
                       help="[Lineage] Mini-batch size for pipeline (-1 = all at once, >0 = mini-batch)")
    parser.add_argument("--min-active-ratio", type=float, default=0.2,
                       help="[Lineage] Skip mutation if active problems ratio < threshold (default: 0.2)")

    # Verification SQL for multi-hop reasoning
    parser.add_argument("--use-verification", action="store_true", default=False,
                       help="[Lineage] Generate auxiliary verification SQLs for multi-hop reasoning")
    parser.add_argument("--verification-top-k", type=int, default=4,
                       help="[Lineage] Number of top candidates to verify per problem (default: 4)")
    parser.add_argument("--verification-temperature", type=float, default=0.3,
                       help="[Lineage] Temperature for verification SQL generation (default: 0.3)")

    # Debug options
    parser.add_argument("--debug", action="store_true", default=False,
                       help="Enable debug logging (detailed progress, vLLM calls, critic scores, etc.)")

    # Control options
    parser.add_argument("--skip-inference", action="store_true",
                       help="Skip inference if prediction file exists")
    parser.add_argument("--inference-only", action="store_true",
                       help="Only run inference, skip evaluation")
    parser.add_argument("--eval-only", action="store_true",
                       help="Only run evaluation, skip inference")

    # Grid search evaluation
    parser.add_argument("--eval", action="store_true", default=True,
                       help="Run evaluation after inference (default: True)")
    parser.add_argument("--no-eval", action="store_false", dest="eval",
                       help="Skip evaluation")
    parser.add_argument("--eval-K-values", type=str, default="4,8,16",
                       help="Comma-separated K values for grid search evaluation (default: 4,8,16)")

    return parser


def parse_args():
    """Parse command line arguments and set defaults."""
    parser = create_parser()
    args = parser.parse_args()

    # Verbose mode is controlled by debug flag
    args.verbose = args.debug

    # Set default data directories
    if args.data_dir is None:
        if args.dataset in ['spider-dev', 'spider-test']:
            args.data_dir = 'data/Spider'
        elif args.dataset == 'bird':
            args.data_dir = 'data/BIRD'
        elif args.dataset == 'synsql':
            args.data_dir = 'data/SynSQL-2.5M'

    return args
