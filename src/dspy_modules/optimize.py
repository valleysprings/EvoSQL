"""
DSPy Prompt Optimization Launcher

Aligned with src/prompt/ structure:
- v3: V3MutationModule, V3ScoreAndTargetModule  (-> v3_skeleton.py)
- v2: V2ElicitModule, V2AggregationModule        (-> v2_execution.py)
- v1: V1RSAModule                                (-> v1_rsa.py)

Usage:
    # With local vLLM (recommended)
    python -m src.dspy_modules.optimize -v v3 -c mutation --vllm-url http://localhost:8000/v1

    # With OpenAI API
    OPENAI_API_KEY=sk-xxx python -m src.dspy_modules.optimize --model openai/gpt-4o-mini

    # Optimize all V3 components
    python -m src.dspy_modules.optimize -v v3 -c all --optimizer mipro

Supported Optimizers:
    - bootstrap: BootstrapFewShot (fast, good for small data)
    - mipro: MIPROv2 (slower, better quality)
    - copro: COPRO (instruction optimization)

Output:
    Optimized modules saved to src/dspy_modules/optimized/
    Use apply_optimized.py to apply to src/prompt/ files
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

try:
    import dspy
except ImportError:
    print("Error: dspy not installed. Run: pip install dspy-ai")
    sys.exit(1)


# ============================================================
# LLM Configuration
# ============================================================

def configure_llm(
    model: str = "Qwen/Qwen2.5-7B-Instruct",
    vllm_url: Optional[str] = None,
    api_base: Optional[str] = None,
    api_key: Optional[str] = None,
    temperature: float = 0.7,
    max_tokens: int = 2048
) -> dspy.LM:
    """Configure DSPy LLM backend."""
    if vllm_url:
        print(f"[LLM] Using vLLM at {vllm_url}")
        print(f"[LLM] Model: {model}")
        lm = dspy.LM(
            f"openai/{model}" if not model.startswith("openai/") else model,
            api_base=vllm_url,
            api_key="EMPTY",
            temperature=temperature,
            max_tokens=max_tokens
        )
    elif api_base:
        print(f"[LLM] Using custom API at {api_base}")
        lm = dspy.LM(
            model,
            api_base=api_base,
            api_key=api_key or os.environ.get("OPENAI_API_KEY", "EMPTY"),
            temperature=temperature,
            max_tokens=max_tokens
        )
    elif model.startswith("openai/"):
        api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            print("[LLM] Warning: OPENAI_API_KEY not set")
        print(f"[LLM] Using OpenAI API with {model}")
        lm = dspy.LM(
            model,
            api_key=api_key,
            temperature=temperature,
            max_tokens=max_tokens
        )
    else:
        default_url = "http://localhost:8000/v1"
        print(f"[LLM] Using default vLLM at {default_url}")
        lm = dspy.LM(
            f"openai/{model}",
            api_base=default_url,
            api_key="EMPTY",
            temperature=temperature,
            max_tokens=max_tokens
        )

    dspy.configure(lm=lm)
    return lm


# ============================================================
# Data Loading
# ============================================================

def load_data(data_path: str, max_samples: int = 500, dev_ratio: float = 0.1) -> tuple:
    """Load and split training data."""
    try:
        from .data_loader import load_training_data, split_train_dev

        print(f"[Data] Loading from {data_path}...")
        examples = load_training_data(data_path, max_samples=max_samples)
        train, dev = split_train_dev(examples, dev_ratio=dev_ratio)
        print(f"[Data] Loaded {len(train)} train, {len(dev)} dev examples")
        return train, dev

    except FileNotFoundError:
        print(f"[Data] File not found: {data_path}")
        print("[Data] Creating synthetic examples for testing...")

        examples = [
            dspy.Example(
                question='Database Schema:\nCREATE TABLE users (id INT, name TEXT, age INT);\n\nQuestion: How many users are there?',
                sql='SELECT COUNT(*) FROM users;',
                skeleton='SELECT AGGREGATION FROM [TABLE]',
                previous_sql='SELECT * FROM users;',
                mutation_target='AGGREGATION',
                mutation_instruction='Add COUNT aggregation',
            ).with_inputs('question', 'skeleton', 'previous_sql', 'mutation_target', 'mutation_instruction')
            for _ in range(20)
        ]

        split = int(len(examples) * (1 - dev_ratio))
        return examples[:split], examples[split:]

    except Exception as e:
        print(f"[Data] Error: {e}")
        raise


# ============================================================
# Optimizer Factory
# ============================================================

def create_optimizer(optimizer_type: str, metric: Any):
    """Create DSPy optimizer."""
    if optimizer_type == 'bootstrap':
        print("[Optimizer] Using BootstrapFewShot")
        return dspy.BootstrapFewShot(
            metric=metric,
            max_bootstrapped_demos=4,
            max_labeled_demos=8
        )
    elif optimizer_type == 'mipro':
        print("[Optimizer] Using MIPROv2")
        return dspy.MIPROv2(
            metric=metric,
            auto="light",
            num_candidates=5,
            init_temperature=0.7
        )
    elif optimizer_type == 'copro':
        print("[Optimizer] Using COPRO")
        return dspy.COPRO(
            metric=metric,
            depth=2,
            breadth=5
        )
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_type}")


# ============================================================
# Metrics
# ============================================================

def get_sql_metric(db_base_path: str):
    """Get SQL execution metric."""
    try:
        from .metrics import ExecutionAccuracy
        return ExecutionAccuracy(db_base_path=db_base_path)
    except Exception as e:
        print(f"[Metric] ExecutionAccuracy failed: {e}, using simple metric")

        def simple_metric(example, prediction):
            sql = getattr(prediction, 'sql', '')
            sql = sql or getattr(prediction, 'improved_sql', '')
            sql = sql or getattr(prediction, 'aggregated_sql', '')
            return bool(sql and sql.strip().upper().startswith('SELECT'))
        return simple_metric


def score_metric(example, prediction):
    """Metric for score/target module."""
    confidence = getattr(prediction, 'confidence', 5)
    try:
        confidence = int(confidence)
    except (ValueError, TypeError):
        confidence = 5
    return confidence >= 7


# ============================================================
# Save Module
# ============================================================

def save_module(module, output_path: Path, name: str):
    """Save optimized module to JSON."""
    output_path.mkdir(parents=True, exist_ok=True)
    json_path = output_path / f"{name}.json"

    if hasattr(module, 'dump_state'):
        try:
            state = module.dump_state()
            with open(json_path, 'w') as f:
                json.dump(state, f, indent=2, default=str)
            print(f"  -> Saved: {json_path}")
            return True
        except Exception as e:
            print(f"  -> JSON save failed: {e}")

    # Fallback to pickle
    try:
        import pickle
        pkl_path = output_path / f"{name}.pkl"
        with open(pkl_path, 'wb') as f:
            pickle.dump(module, f)
        print(f"  -> Saved (pickle): {pkl_path}")
        return True
    except Exception as e:
        print(f"  -> Failed to save: {e}")
        return False


# ============================================================
# V3 Optimization (aligned with v3_skeleton.py)
# ============================================================

def optimize_v3_mutation(optimizer, train_examples, output_dir: Path, optimizer_name: str):
    """
    Optimize V3 Mutation Module.
    Corresponds to: SQL_MUTATION_SYSTEM + SQL_MUTATION_TEMPLATE in v3_skeleton.py
    """
    print("\n" + "=" * 60)
    print("Optimizing V3 Mutation (-> SQL_MUTATION_SYSTEM/TEMPLATE)")
    print("=" * 60)

    try:
        from .prompts.v3_modules import V3MutationModule
        module = V3MutationModule()

        print("  Compiling...")
        optimized = optimizer.compile(module, trainset=train_examples[:100])
        save_module(optimized, output_dir, f"v3_mutation_{optimizer_name}")
        return optimized

    except Exception as e:
        print(f"  Error: {e}")
        import traceback
        traceback.print_exc()
        return None


def optimize_v3_score_target(optimizer, train_examples, output_dir: Path, optimizer_name: str):
    """
    Optimize V3 Score and Target Module.
    Corresponds to: SQL_SCORE_AND_TARGET_PROMPT in v3_skeleton.py
    """
    print("\n" + "=" * 60)
    print("Optimizing V3 Score+Target (-> SQL_SCORE_AND_TARGET_PROMPT)")
    print("=" * 60)

    try:
        from .prompts.v3_modules import V3ScoreAndTargetModule
        module = V3ScoreAndTargetModule()

        print("  Compiling...")
        optimized = optimizer.compile(module, trainset=train_examples[:100])
        save_module(optimized, output_dir, f"v3_score_target_{optimizer_name}")
        return optimized

    except Exception as e:
        print(f"  Error: {e}")
        import traceback
        traceback.print_exc()
        return None


# ============================================================
# V2 Optimization (aligned with v2_execution.py)
# ============================================================

def optimize_v2_elicit(optimizer, train_examples, output_dir: Path, optimizer_name: str):
    """
    Optimize V2 Elicit Module.
    Corresponds to: SQL_ELICIT_SYSTEM + SQL_ELICIT_INSTRUCTIONS in v2_execution.py
    """
    print("\n" + "=" * 60)
    print("Optimizing V2 Elicit (-> SQL_ELICIT_SYSTEM/INSTRUCTIONS)")
    print("=" * 60)

    try:
        from .prompts.v2_modules import V2ElicitModule
        module = V2ElicitModule()

        print("  Compiling...")
        optimized = optimizer.compile(module, trainset=train_examples[:100])
        save_module(optimized, output_dir, f"v2_elicit_{optimizer_name}")
        return optimized

    except Exception as e:
        print(f"  Error: {e}")
        import traceback
        traceback.print_exc()
        return None


def optimize_v2_aggregation(optimizer, train_examples, output_dir: Path, optimizer_name: str):
    """
    Optimize V2 Aggregation Module.
    Corresponds to: SQL_AGGREGATION_SYSTEM + SQL_AGGREGATION_INSTRUCTIONS in v2_execution.py
    """
    print("\n" + "=" * 60)
    print("Optimizing V2 Aggregation (-> SQL_AGGREGATION_SYSTEM/INSTRUCTIONS)")
    print("=" * 60)

    try:
        from .prompts.v2_modules import V2AggregationModule
        module = V2AggregationModule()

        print("  Compiling...")
        optimized = optimizer.compile(module, trainset=train_examples[:100])
        save_module(optimized, output_dir, f"v2_aggregation_{optimizer_name}")
        return optimized

    except Exception as e:
        print(f"  Error: {e}")
        import traceback
        traceback.print_exc()
        return None


# ============================================================
# V1 Optimization (aligned with v1_rsa.py)
# ============================================================

def optimize_v1_rsa(optimizer, train_examples, output_dir: Path, optimizer_name: str):
    """
    Optimize V1 RSA Module.
    Corresponds to: RSA_SQL_SYSTEM + RSA_SQL_INSTRUCTIONS in v1_rsa.py
    """
    print("\n" + "=" * 60)
    print("Optimizing V1 RSA (-> RSA_SQL_SYSTEM/INSTRUCTIONS)")
    print("=" * 60)

    try:
        from .prompts.v1_modules import V1RSAModule
        module = V1RSAModule()

        print("  Compiling...")
        optimized = optimizer.compile(module, trainset=train_examples[:100])
        save_module(optimized, output_dir, f"v1_rsa_{optimizer_name}")
        return optimized

    except Exception as e:
        print(f"  Error: {e}")
        import traceback
        traceback.print_exc()
        return None


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="DSPy Prompt Optimization (aligned with src/prompt/)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    # Version and component
    parser.add_argument(
        '--version', '-v',
        choices=['v1', 'v2', 'v3'],
        default='v3',
        help='Version to optimize (default: v3)'
    )
    parser.add_argument(
        '--component', '-c',
        choices=['all', 'mutation', 'score_target', 'elicit', 'aggregation', 'rsa'],
        default='all',
        help='Component to optimize (default: all)'
    )

    # Optimizer
    parser.add_argument(
        '--optimizer', '-o',
        choices=['bootstrap', 'mipro', 'copro'],
        default='bootstrap',
        help='Optimizer type (default: bootstrap)'
    )

    # LLM configuration
    parser.add_argument('--model', '-m', default='Qwen/Qwen2.5-7B-Instruct')
    parser.add_argument('--vllm-url', default=None)
    parser.add_argument('--api-base', default=None)
    parser.add_argument('--api-key', default=None)

    # Data and paths
    parser.add_argument('--data-path', default='data/train.parquet')
    parser.add_argument('--db-path', default='data/BIRD/database')
    parser.add_argument('--max-samples', type=int, default=500)
    parser.add_argument('--output-dir', default='src/dspy_modules/optimized')

    # Generation settings
    parser.add_argument('--temperature', type=float, default=0.7)
    parser.add_argument('--max-tokens', type=int, default=2048)

    args = parser.parse_args()

    # Print configuration
    print("\n" + "=" * 60)
    print("DSPy Prompt Optimization")
    print("=" * 60)
    print(f"Version:     {args.version}")
    print(f"Component:   {args.component}")
    print(f"Optimizer:   {args.optimizer}")
    print(f"Model:       {args.model}")
    print(f"vLLM URL:    {args.vllm_url or 'auto'}")
    print(f"Output:      {args.output_dir}")
    print("=" * 60)

    # Mapping: what gets optimized for each version
    print("\nPrompt Mapping:")
    if args.version == 'v3':
        print("  v3_mutation    -> src/prompt/v3_skeleton.py: SQL_MUTATION_SYSTEM/TEMPLATE")
        print("  v3_score_target -> src/prompt/v3_skeleton.py: SQL_SCORE_AND_TARGET_PROMPT")
    elif args.version == 'v2':
        print("  v2_elicit      -> src/prompt/v2_execution.py: SQL_ELICIT_SYSTEM/INSTRUCTIONS")
        print("  v2_aggregation -> src/prompt/v2_execution.py: SQL_AGGREGATION_SYSTEM/INSTRUCTIONS")
    elif args.version == 'v1':
        print("  v1_rsa         -> src/prompt/v1_rsa.py: RSA_SQL_SYSTEM/INSTRUCTIONS")

    # Configure LLM
    print("\n[1/4] Configuring LLM...")
    configure_llm(
        model=args.model,
        vllm_url=args.vllm_url,
        api_base=args.api_base,
        api_key=args.api_key,
        temperature=args.temperature,
        max_tokens=args.max_tokens
    )

    # Load data
    print("\n[2/4] Loading data...")
    train_examples, dev_examples = load_data(args.data_path, args.max_samples)

    # Create optimizer
    print("\n[3/4] Creating optimizer...")
    if args.component == 'score_target':
        metric = score_metric
    else:
        metric = get_sql_metric(args.db_path)

    optimizer = create_optimizer(args.optimizer, metric=metric)

    # Run optimization
    print("\n[4/4] Running optimization...")
    output_dir = Path(args.output_dir)
    start_time = datetime.now()

    if args.version == 'v3':
        if args.component in ['all', 'mutation']:
            optimize_v3_mutation(optimizer, train_examples, output_dir, args.optimizer)
        if args.component in ['all', 'score_target']:
            optimize_v3_score_target(optimizer, train_examples, output_dir, args.optimizer)

    elif args.version == 'v2':
        if args.component in ['all', 'elicit']:
            optimize_v2_elicit(optimizer, train_examples, output_dir, args.optimizer)
        if args.component in ['all', 'aggregation']:
            optimize_v2_aggregation(optimizer, train_examples, output_dir, args.optimizer)

    elif args.version == 'v1':
        if args.component in ['all', 'rsa']:
            optimize_v1_rsa(optimizer, train_examples, output_dir, args.optimizer)

    # Summary
    duration = datetime.now() - start_time
    print("\n" + "=" * 60)
    print("Optimization Complete!")
    print("=" * 60)
    print(f"Duration: {duration}")
    print(f"Output:   {output_dir}")

    if output_dir.exists():
        files = list(output_dir.glob(f'{args.version}*'))
        if files:
            print("\nSaved files:")
            for f in sorted(files):
                print(f"  - {f.name}")

    print("\nNext step: Apply optimizations to src/prompt/")
    print("  python -m src.dspy_modules.apply_optimized --preview")
    print("  python -m src.dspy_modules.apply_optimized --apply " + args.version)


if __name__ == '__main__':
    main()
