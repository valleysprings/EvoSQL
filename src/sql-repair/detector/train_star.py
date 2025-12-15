#!/usr/bin/env python3
"""
STaR (Self-Taught Reasoner) Training for SQL Critic.

Implements the full STaR training loop:
1. Generate rationalization with current model
2. Rejection sampling: verify target matches expected
3. Train on accepted samples
4. Repeat with rejected samples using improved model

Usage:
    python src/sql-repair/detector/train_star.py \
        --model models/qwen3-30b \
        --data data/critic-data/full/v3/synsql/origin/qwen3-30b/critic_training.jsonl \
        --output models/critic/qwen3-30b-star \
        --num-rounds 3
"""

import os
import sys
import json
import argparse
import shutil
import tempfile
import re
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from tqdm import tqdm
import torch

# Add paths
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../..'))


# =============================================================================
# Prompts
# =============================================================================

RATIONALIZATION_SYSTEM = """You are a SQL expert analyzing query correctness.
Given a question, a predicted SQL, and the correct (gold) SQL, you must:
1. Identify what's wrong with the predicted SQL
2. Score it on 4 dimensions (1-10 scale)
3. Identify which clause needs fixing

Be precise and concise in your reasoning."""

RATIONALIZATION_USER = """Question: {question}

Predicted SQL:
```sql
{pred_sql}
```
Execution Result: {exec_result}

Correct (Gold) SQL:
```sql
{gold_sql}
```
Gold Result: {gold_result}

Analyze the predicted SQL and output in this exact JSON format:
```json
{{
  "scores": {{
    "syntax": <1-10, 10=perfect syntax>,
    "schema": <1-10, 10=correct tables/columns>,
    "logic": <1-10, 10=correct filtering/conditions>,
    "completeness": <1-10, 10=all required columns/aggregations>
  }},
  "target": "<clause to fix: SELECT|FROM|WHERE|JOIN|GROUP_BY|HAVING|ORDER_BY|LIMIT|AGGREGATION|DISTINCT|SUBQUERY|NONE>",
  "reasoning": "<1-2 sentence explanation of the main error>"
}}
```

Output ONLY the JSON, no other text."""


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class STaRConfig:
    """Configuration for STaR training."""
    model_path: str
    data_path: str
    output_dir: str

    # STaR parameters
    num_rounds: int = 3
    max_samples_per_round: int = 0  # 0 = all

    # Generation parameters
    gen_batch_size: int = 64
    gen_temperature: float = 0.7  # Higher for diversity
    gen_max_tokens: int = 512
    gen_num_samples: int = 8  # Generate N samples per entry, accept if any matches
    tensor_parallel_size: int = 8
    gpu_memory_utilization: float = 0.9

    # Training parameters
    train_batch_size: int = 4
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2e-5
    num_epochs: int = 1  # epochs per round
    warmup_ratio: float = 0.1

    # LoRA parameters
    use_lora: bool = True
    lora_rank: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.05

    # Misc
    seed: int = 42
    bf16: bool = True


# =============================================================================
# Generation (vLLM)
# =============================================================================

class RationalizationGenerator:
    """Generate rationalization using vLLM."""

    def __init__(self, model_path: str, config: STaRConfig):
        self.model_path = model_path
        self.config = config
        self.llm = None
        self.sampling_params = None

    def load_model(self):
        """Load vLLM model."""
        from vllm import LLM, SamplingParams

        print(f"\n[Generator] Loading model: {self.model_path}")
        print(f"  TP size: {self.config.tensor_parallel_size}")
        print(f"  GPU memory: {self.config.gpu_memory_utilization:.0%}")

        self.llm = LLM(
            model=self.model_path,
            tensor_parallel_size=self.config.tensor_parallel_size,
            trust_remote_code=True,
            max_model_len=4096,
            gpu_memory_utilization=self.config.gpu_memory_utilization,
        )
        self.sampling_params = SamplingParams(
            temperature=self.config.gen_temperature,
            max_tokens=self.config.gen_max_tokens,
            n=self.config.gen_num_samples,  # Generate N samples per entry
            stop=["```\n\n", "\n\n\n"],
        )
        print(f"  Samples per entry: {self.config.gen_num_samples}")
        print("  Model loaded successfully")

    def unload_model(self):
        """Unload vLLM model to free GPU memory."""
        if self.llm is not None:
            del self.llm
            self.llm = None
            torch.cuda.empty_cache()
            print("[Generator] Model unloaded")

    def build_prompt(self, entry: Dict) -> str:
        """Build chat prompt for rationalization."""
        user_prompt = RATIONALIZATION_USER.format(
            question=entry.get('question', ''),
            pred_sql=entry.get('pred_sql', ''),
            exec_result=str(entry.get('exec_result', ''))[:500],
            gold_sql=entry.get('gold_sql', ''),
            gold_result=str(entry.get('gold_result', ''))[:500],
        )
        # Format as chat
        return (
            f"<|im_start|>system\n{RATIONALIZATION_SYSTEM}<|im_end|>\n"
            f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

    def parse_response(self, response: str) -> Optional[Dict]:
        """Parse LLM response to extract JSON."""
        try:
            # Try to extract JSON from code block
            json_match = re.search(r'```json\s*(.*?)\s*```', response, re.DOTALL)
            if json_match:
                json_str = json_match.group(1)
            else:
                # Try to find raw JSON
                json_match = re.search(r'\{[^{}]*"scores"[^{}]*\}', response, re.DOTALL)
                if json_match:
                    json_str = json_match.group(0)
                else:
                    json_str = response.strip()

            data = json.loads(json_str)

            # Validate structure
            if 'scores' in data and 'target' in data:
                scores = data.get('scores', {})
                for key in ['syntax', 'schema', 'logic', 'completeness']:
                    if key not in scores:
                        scores[key] = 5
                    else:
                        scores[key] = max(1, min(10, int(scores[key])))
                data['scores'] = scores

                valid_targets = [
                    "SELECT", "FROM", "WHERE", "JOIN", "GROUP_BY", "HAVING",
                    "ORDER_BY", "LIMIT", "AGGREGATION", "DISTINCT", "SUBQUERY",
                    "NONE", "GENERAL"
                ]
                if data.get('target') not in valid_targets:
                    data['target'] = 'GENERAL'

                if 'reasoning' not in data or not data['reasoning']:
                    data['reasoning'] = 'Query has errors.'

                return data
        except Exception:
            pass
        return None

    def generate(self, entries: List[Dict]) -> List[Tuple[Dict, List[Dict]]]:
        """
        Generate rationalization for entries.

        Returns list of (entry, [parsed_samples]) tuples.
        Each entry has N parsed samples (some may be None if parsing failed).
        """
        if self.llm is None:
            self.load_model()

        results = []

        # Process in batches
        for i in tqdm(range(0, len(entries), self.config.gen_batch_size),
                      desc="Generating"):
            batch = entries[i:i + self.config.gen_batch_size]
            prompts = [self.build_prompt(e) for e in batch]

            outputs = self.llm.generate(prompts, self.sampling_params)

            for entry, output in zip(batch, outputs):
                # Parse all N samples
                parsed_samples = []
                for sample_output in output.outputs:
                    response = sample_output.text
                    parsed = self.parse_response(response)
                    if parsed is not None:
                        parsed_samples.append(parsed)
                results.append((entry, parsed_samples))

        return results


# =============================================================================
# Rejection Sampling
# =============================================================================

def rejection_sample(
    results: List[Tuple[Dict, List[Dict]]]
) -> Tuple[List[Dict], List[Dict]]:
    """
    Apply rejection sampling based on target match.

    Accept if ANY of the N samples matches the expected target.

    Args:
        results: List of (entry, [parsed_samples]) tuples

    Returns:
        (accepted, rejected) - Lists of entries
    """
    accepted = []
    rejected = []

    for entry, samples in results:
        if not samples:
            # All parsing failed -> reject
            rejected.append(entry)
            continue

        expected_target = entry.get('correct_target', 'GENERAL')

        # Check if ANY sample matches
        matched_sample = None
        for sample in samples:
            if sample.get('target', 'GENERAL') == expected_target:
                matched_sample = sample
                break

        if matched_sample:
            # Accept: add rationalization to entry
            entry['rationalized_scores'] = matched_sample['scores']
            entry['rationalized_target'] = matched_sample['target']
            entry['rationalized_reasoning'] = matched_sample['reasoning']
            accepted.append(entry)
        else:
            # Reject: no sample matched
            rejected.append(entry)

    return accepted, rejected


# =============================================================================
# Training
# =============================================================================

def prepare_training_data(
    accepted: List[Dict],
    output_dir: Path,
    val_ratio: float = 0.1
) -> Tuple[Path, Path]:
    """
    Prepare training data in LlamaFactory format.

    Returns paths to train.json and dataset_info.json
    """
    import random
    random.shuffle(accepted)

    # Split train/val
    val_size = int(len(accepted) * val_ratio)
    val_data = accepted[:val_size]
    train_data = accepted[val_size:]

    # Convert to LlamaFactory format
    def to_conversation(entry: Dict) -> Dict:
        system_prompt = (
            "You are a SQL quality evaluator. Analyze the given SQL query and provide:\n"
            "1. Scores (1-10) for syntax, schema, logic, completeness\n"
            "2. Target clause that needs fixing (or NONE if correct)\n"
            "3. Brief reasoning\n\n"
            "Output as JSON."
        )

        user_prompt = f"""Question: {entry.get('question', '')}

SQL Query:
```sql
{entry.get('pred_sql', '')}
```

Database Schema:
{entry.get('schema_info', 'Not provided')}

Evaluate this SQL query."""

        response = json.dumps({
            'scores': entry.get('rationalized_scores', {}),
            'target': entry.get('rationalized_target', 'GENERAL'),
            'reasoning': entry.get('rationalized_reasoning', '')
        }, ensure_ascii=False)

        return {
            'conversations': [
                {'from': 'system', 'value': system_prompt},
                {'from': 'human', 'value': user_prompt},
                {'from': 'gpt', 'value': response}
            ]
        }

    train_conversations = [to_conversation(e) for e in train_data]
    val_conversations = [to_conversation(e) for e in val_data]

    # Save
    data_dir = output_dir / 'data'
    data_dir.mkdir(parents=True, exist_ok=True)

    train_path = data_dir / 'train.json'
    val_path = data_dir / 'val.json'

    with open(train_path, 'w', encoding='utf-8') as f:
        json.dump(train_conversations, f, ensure_ascii=False, indent=2)

    with open(val_path, 'w', encoding='utf-8') as f:
        json.dump(val_conversations, f, ensure_ascii=False, indent=2)

    # Create dataset_info.json
    dataset_info = {
        'critic_train': {
            'file_name': 'train.json',
            'formatting': 'sharegpt',
            'columns': {'messages': 'conversations'}
        },
        'critic_val': {
            'file_name': 'val.json',
            'formatting': 'sharegpt',
            'columns': {'messages': 'conversations'}
        }
    }

    with open(data_dir / 'dataset_info.json', 'w') as f:
        json.dump(dataset_info, f, indent=2)

    print(f"  Training data: {len(train_data)} samples")
    print(f"  Validation data: {len(val_data)} samples")

    return data_dir, train_path


def run_training(
    model_path: str,
    data_dir: Path,
    output_dir: Path,
    config: STaRConfig,
    round_num: int
) -> str:
    """
    Run SFT training using LlamaFactory.

    Returns path to trained model.
    """
    import subprocess
    import yaml

    round_output = output_dir / f'round_{round_num}'
    round_output.mkdir(parents=True, exist_ok=True)

    # Create LlamaFactory config
    lf_config = {
        # Model
        'model_name_or_path': model_path,
        'trust_remote_code': True,

        # Method
        'stage': 'sft',
        'do_train': True,
        'finetuning_type': 'lora' if config.use_lora else 'full',

        # Dataset
        'dataset': 'critic_train',
        'eval_dataset': 'critic_val',
        'dataset_dir': str(data_dir),
        'template': 'qwen',
        'cutoff_len': 2048,
        'overwrite_cache': True,
        'preprocessing_num_workers': 8,

        # Output
        'output_dir': str(round_output),
        'logging_steps': 10,
        'save_steps': 500,
        'save_total_limit': 2,
        'overwrite_output_dir': True,
        'report_to': 'none',

        # Training
        'per_device_train_batch_size': config.train_batch_size,
        'gradient_accumulation_steps': config.gradient_accumulation_steps,
        'learning_rate': config.learning_rate,
        'num_train_epochs': config.num_epochs,
        'lr_scheduler_type': 'cosine',
        'warmup_ratio': config.warmup_ratio,
        'optim': 'adamw_torch',

        # Mixed Precision
        'bf16': config.bf16,
        'fp16': not config.bf16,

        # Evaluation
        'eval_strategy': 'steps',
        'eval_steps': 500,
        'per_device_eval_batch_size': config.train_batch_size,
    }

    # Add LoRA config
    if config.use_lora:
        lf_config.update({
            'lora_target': 'all',
            'lora_rank': config.lora_rank,
            'lora_alpha': config.lora_alpha,
            'lora_dropout': config.lora_dropout,
        })

    # Save config
    config_path = round_output / 'train_config.yaml'
    with open(config_path, 'w') as f:
        yaml.dump(lf_config, f, default_flow_style=False)

    # Run training
    print(f"\n[Training] Round {round_num}")
    print(f"  Config: {config_path}")
    print(f"  Output: {round_output}")

    cmd = [
        'llamafactory-cli', 'train', str(config_path)
    ]

    env = os.environ.copy()
    env['FORCE_TORCHRUN'] = '1'
    env['DISABLE_VERSION_CHECK'] = '1'

    subprocess.run(cmd, check=True, env=env)

    return str(round_output)


def merge_lora(base_model: str, lora_path: str, output_path: str):
    """Merge LoRA weights into base model."""
    import subprocess

    print(f"\n[Merge] Merging LoRA into base model")
    print(f"  Base: {base_model}")
    print(f"  LoRA: {lora_path}")
    print(f"  Output: {output_path}")

    cmd = [
        'llamafactory-cli', 'export',
        '--model_name_or_path', base_model,
        '--adapter_name_or_path', lora_path,
        '--template', 'qwen',
        '--finetuning_type', 'lora',
        '--export_dir', output_path,
        '--export_size', '4',
        '--export_legacy_format', 'false',
    ]

    subprocess.run(cmd, check=True)
    print("  Merge complete")


# =============================================================================
# Main STaR Loop
# =============================================================================

def run_star_training(config: STaRConfig):
    """Run the full STaR training loop."""

    print("=" * 72)
    print("STaR Training for SQL Critic")
    print("=" * 72)
    print(f"Model: {config.model_path}")
    print(f"Data: {config.data_path}")
    print(f"Output: {config.output_dir}")
    print(f"Rounds: {config.num_rounds}")
    print("=" * 72)

    # Load data
    print("\n[Data] Loading critic training data...")
    entries = []
    with open(config.data_path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                entries.append(json.loads(line.strip()))
            except json.JSONDecodeError:
                continue
    print(f"  Loaded {len(entries)} entries")

    if config.max_samples_per_round > 0:
        entries = entries[:config.max_samples_per_round]
        print(f"  Limited to {len(entries)} samples")

    # Setup
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    current_model = config.model_path
    remaining = entries.copy()
    all_accepted = []

    generator = RationalizationGenerator(current_model, config)

    # STaR loop
    for round_num in range(1, config.num_rounds + 1):
        print(f"\n{'=' * 72}")
        print(f"ROUND {round_num}/{config.num_rounds}")
        print(f"{'=' * 72}")
        print(f"Remaining samples: {len(remaining)}")

        if len(remaining) == 0:
            print("No remaining samples. Stopping.")
            break

        # Step 1: Generate rationalization
        print(f"\n[Step 1] Generating rationalization with {current_model}")
        generator.model_path = current_model
        generator.load_model()
        results = generator.generate(remaining)
        generator.unload_model()

        # Step 2: Rejection sampling
        print(f"\n[Step 2] Rejection sampling")
        accepted, rejected = rejection_sample(results)
        print(f"  Accepted: {len(accepted)} ({len(accepted)/len(remaining)*100:.1f}%)")
        print(f"  Rejected: {len(rejected)} ({len(rejected)/len(remaining)*100:.1f}%)")

        all_accepted.extend(accepted)
        remaining = rejected

        if len(accepted) == 0:
            print("  No samples accepted this round. Continuing with same model.")
            continue

        # Step 3: Prepare training data
        print(f"\n[Step 3] Preparing training data")
        data_dir, _ = prepare_training_data(all_accepted, output_dir)

        # Step 4: Train
        print(f"\n[Step 4] Training on {len(all_accepted)} accepted samples")
        trained_path = run_training(
            model_path=config.model_path,  # Always use base model for LoRA
            data_dir=data_dir,
            output_dir=output_dir,
            config=config,
            round_num=round_num
        )

        # Step 5: Merge LoRA for next round (if using LoRA)
        if config.use_lora and round_num < config.num_rounds:
            merged_path = str(output_dir / f'merged_round_{round_num}')
            merge_lora(config.model_path, trained_path, merged_path)
            current_model = merged_path
        else:
            current_model = trained_path

    # Final summary
    print(f"\n{'=' * 72}")
    print("STaR Training Complete!")
    print(f"{'=' * 72}")
    print(f"Total accepted: {len(all_accepted)}/{len(entries)} ({len(all_accepted)/len(entries)*100:.1f}%)")
    print(f"Remaining rejected: {len(remaining)}")
    print(f"Final model: {current_model}")
    print(f"Output: {output_dir}")

    # Save accepted data
    accepted_path = output_dir / 'accepted_samples.jsonl'
    with open(accepted_path, 'w', encoding='utf-8') as f:
        for entry in all_accepted:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')
    print(f"Accepted samples saved to: {accepted_path}")

    # Save rejected data
    if remaining:
        rejected_path = output_dir / 'rejected_samples.jsonl'
        with open(rejected_path, 'w', encoding='utf-8') as f:
            for entry in remaining:
                f.write(json.dumps(entry, ensure_ascii=False) + '\n')
        print(f"Rejected samples saved to: {rejected_path}")


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="STaR Training for SQL Critic",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Required
    parser.add_argument('--model', type=str, required=True,
                       help='Base model path')
    parser.add_argument('--data', type=str, required=True,
                       help='Critic training data (JSONL)')
    parser.add_argument('--output', type=str, required=True,
                       help='Output directory')

    # STaR parameters
    parser.add_argument('--num-rounds', type=int, default=3,
                       help='Number of STaR rounds')
    parser.add_argument('--max-samples', type=int, default=0,
                       help='Max samples per round (0=all)')

    # Generation parameters
    parser.add_argument('--gen-batch-size', type=int, default=64,
                       help='Batch size for generation')
    parser.add_argument('--tensor-parallel', type=int, default=8,
                       help='Tensor parallel size for vLLM')
    parser.add_argument('--gpu-memory', type=float, default=0.9,
                       help='GPU memory utilization')

    # Training parameters
    parser.add_argument('--train-batch-size', type=int, default=4,
                       help='Training batch size per device')
    parser.add_argument('--grad-accum', type=int, default=8,
                       help='Gradient accumulation steps')
    parser.add_argument('--lr', type=float, default=2e-5,
                       help='Learning rate')
    parser.add_argument('--epochs', type=int, default=1,
                       help='Epochs per round')

    # LoRA
    parser.add_argument('--no-lora', action='store_true',
                       help='Disable LoRA (full fine-tuning)')
    parser.add_argument('--lora-rank', type=int, default=64,
                       help='LoRA rank')

    args = parser.parse_args()

    config = STaRConfig(
        model_path=args.model,
        data_path=args.data,
        output_dir=args.output,
        num_rounds=args.num_rounds,
        max_samples_per_round=args.max_samples,
        gen_batch_size=args.gen_batch_size,
        tensor_parallel_size=args.tensor_parallel,
        gpu_memory_utilization=args.gpu_memory,
        train_batch_size=args.train_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        num_epochs=args.epochs,
        use_lora=not args.no_lora,
        lora_rank=args.lora_rank,
    )

    run_star_training(config)


if __name__ == '__main__':
    main()
