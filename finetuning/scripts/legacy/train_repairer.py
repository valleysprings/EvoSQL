#!/usr/bin/env python3
"""
Phase 4: Train SQL Repairer with GRPO using veRL

This script trains the repairer model using Group Relative Policy Optimization (GRPO)
with veRL framework.

Usage:
    # Basic GRPO training
    python finetuning/scripts/train_repairer.py \
        --config finetuning/configs/repairer_grpo.yaml \
        --data finetuning/data/repairer_train.jsonl

    # SFT baseline (for comparison)
    python finetuning/scripts/train_repairer.py \
        --config finetuning/configs/repairer_grpo.yaml \
        --data finetuning/data/repairer_train.jsonl \
        --method sft
"""

import os
import sys
import json
import argparse
import yaml
import sqlite3
import hashlib
import re
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass

import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def load_config(config_path: str) -> Dict:
    """Load YAML configuration file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def load_jsonl_dataset(file_path: str) -> List[Dict]:
    """Load dataset from JSONL file."""
    data = []
    with open(file_path, 'r') as f:
        for line in f:
            data.append(json.loads(line))
    return data


# ============================================================================
# Reward Functions for GRPO
# ============================================================================

def parse_sql_from_response(response: str) -> str:
    """Extract SQL from model response."""
    # Try to extract from ```sql ... ``` blocks
    pattern = r"```sql\s*(.*?)\s*```"
    sql_blocks = re.findall(pattern, response, re.DOTALL)

    if sql_blocks:
        return sql_blocks[-1].strip()

    # Fallback: try to find SELECT statement
    select_match = re.search(r'(SELECT\s+.*?)(?:;|\Z)', response, re.DOTALL | re.IGNORECASE)
    if select_match:
        return select_match.group(1).strip()

    return response.strip()


def execute_sql(sql: str, db_path: str, timeout: float = 30.0) -> tuple:
    """
    Execute SQL and return (success, result_hash).
    """
    try:
        conn = sqlite3.connect(db_path, timeout=timeout)
        conn.execute("PRAGMA busy_timeout = 30000")
        cursor = conn.cursor()
        cursor.execute(sql)
        result = cursor.fetchall()
        conn.close()

        # Hash the result for comparison
        if result:
            sorted_result = sorted([tuple(r) for r in result])
            result_hash = hashlib.md5(str(sorted_result).encode()).hexdigest()[:16]
        else:
            result_hash = "EMPTY"

        return True, result_hash
    except Exception as e:
        return False, str(e)


def is_syntax_valid(sql: str) -> bool:
    """Check if SQL is syntactically valid."""
    try:
        # Simple check using in-memory SQLite
        conn = sqlite3.connect(":memory:")
        cursor = conn.cursor()
        # Try to explain the query (catches most syntax errors)
        cursor.execute(f"EXPLAIN {sql}")
        conn.close()
        return True
    except:
        return False


def compute_edit_distance(s1: str, s2: str) -> int:
    """Compute Levenshtein edit distance between two strings."""
    if len(s1) < len(s2):
        return compute_edit_distance(s2, s1)

    if len(s2) == 0:
        return len(s1)

    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row

    return previous_row[-1]


def compute_reward(
    repaired_sql: str,
    gold_sql: str,
    original_sql: str,
    db_path: str = None,
    reward_weights: Dict = None,
) -> float:
    """
    Compute reward for a repaired SQL.

    Returns float in range [-0.5, 1.5]
    """
    if reward_weights is None:
        reward_weights = {
            'execution_match': 1.0,
            'syntax_correct': 0.3,
            'minimal_edit': 0.2,
        }

    reward = 0.0

    # 1. Execution match (most important) - requires db_path
    if db_path and Path(db_path).exists():
        pred_success, pred_hash = execute_sql(repaired_sql, db_path)
        gold_success, gold_hash = execute_sql(gold_sql, db_path)

        if pred_success and gold_success and pred_hash == gold_hash:
            reward += reward_weights['execution_match']
        elif not pred_success:
            reward -= 0.5  # Penalty for execution error
    else:
        # Fallback: string comparison (normalized)
        normalized_pred = re.sub(r'\s+', ' ', repaired_sql.upper().strip())
        normalized_gold = re.sub(r'\s+', ' ', gold_sql.upper().strip())
        if normalized_pred == normalized_gold:
            reward += reward_weights['execution_match']

    # 2. Syntax bonus
    if is_syntax_valid(repaired_sql):
        reward += reward_weights['syntax_correct']

    # 3. Minimal edit bonus
    edit_distance = compute_edit_distance(original_sql.lower(), repaired_sql.lower())
    gold_distance = compute_edit_distance(original_sql.lower(), gold_sql.lower())
    if gold_distance > 0 and edit_distance <= gold_distance * 1.5:
        reward += reward_weights['minimal_edit']

    return reward


# ============================================================================
# veRL GRPO Training
# ============================================================================

def run_verl_grpo_training(
    config: Dict,
    train_data: List[Dict],
    output_dir: str,
    model_path: str = None,
):
    """Run GRPO training using veRL."""

    try:
        from verl.trainer.ppo.ray_trainer import RayPPOTrainer
        from verl import DataProto
    except ImportError:
        print("veRL not available for GRPO training")
        print("Falling back to SFT training...")
        return run_sft_training(config, train_data, output_dir, model_path)

    # Prepare data in veRL format
    print("Preparing data for veRL GRPO...")

    prompts = []
    for sample in train_data:
        prompt = sample.get('prompt', '')
        if not prompt and 'messages' in sample:
            # Convert chat format to prompt
            messages = sample['messages']
            prompt = "\n".join([f"{m['role']}: {m['content']}" for m in messages])

        prompts.append({
            "prompt": prompt,
            "metadata": sample.get('metadata', {}),
        })

    # Create reward function for veRL
    reward_weights = config.get('grpo', {}).get('reward_weights', {})

    def reward_function(responses: List[str], prompts: List[Dict]) -> List[float]:
        """Compute rewards for a batch of responses."""
        rewards = []
        for response, prompt_data in zip(responses, prompts):
            metadata = prompt_data.get('metadata', {})
            gold_sql = metadata.get('gold_sql', '')
            original_sql = metadata.get('error_sql', '')

            repaired_sql = parse_sql_from_response(response)
            reward = compute_reward(
                repaired_sql=repaired_sql,
                gold_sql=gold_sql,
                original_sql=original_sql,
                reward_weights=reward_weights,
            )
            rewards.append(reward)
        return rewards

    # veRL training config
    verl_config = {
        "model": {
            "path": model_path or config['model']['base_model'],
        },
        "training": {
            "num_epochs": config['training'].get('num_train_epochs', 2),
            "batch_size": config['training'].get('per_device_train_batch_size', 2),
            "gradient_accumulation_steps": config['training'].get('gradient_accumulation_steps', 8),
            "learning_rate": config['training'].get('learning_rate', 1e-4),
        },
        "grpo": {
            "num_samples": config.get('grpo', {}).get('num_samples', 4),
            "temperature": config.get('grpo', {}).get('temperature', 0.7),
            "kl_coef": config.get('grpo', {}).get('kl_coef', 0.05),
        },
        "output_dir": output_dir,
    }

    print("Starting veRL GRPO training...")
    print(f"Config: {verl_config}")

    # Note: This is a simplified interface. In practice, you would
    # use veRL's full configuration and launch with Ray.
    print("\n" + "=" * 50)
    print("veRL GRPO Training Configuration")
    print("=" * 50)
    print(f"Model: {verl_config['model']['path']}")
    print(f"Output: {output_dir}")
    print(f"Samples per prompt: {verl_config['grpo']['num_samples']}")
    print(f"Temperature: {verl_config['grpo']['temperature']}")
    print(f"KL coefficient: {verl_config['grpo']['kl_coef']}")
    print("=" * 50)

    print("\nTo run veRL GRPO training, use the veRL CLI:")
    print(f"""
    python -m verl.trainer.main_ppo \\
        --config finetuning/configs/repairer_grpo.yaml \\
        --data.train_file {output_dir}/../repairer_train.jsonl \\
        --trainer.output_dir {output_dir}
    """)

    return verl_config


# ============================================================================
# SFT Training (Baseline / Fallback)
# ============================================================================

def run_sft_training(
    config: Dict,
    train_data: List[Dict],
    output_dir: str,
    model_path: str = None,
):
    """Run SFT training as baseline or fallback."""

    from transformers import (
        TrainingArguments,
        Trainer,
        DataCollatorForSeq2Seq,
    )
    from peft import (
        LoraConfig,
        get_peft_model,
        TaskType,
    )

    model_name = model_path or config['model']['base_model']
    print(f"\nRunning SFT training with model: {model_name}")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load model (no device_map for distributed training)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )

    # Enable gradient checkpointing to save memory
    if config['training'].get('gradient_checkpointing', False):
        model.gradient_checkpointing_enable()
        print("Gradient checkpointing enabled")

    # Setup LoRA
    lora_config = config.get('lora', {})
    peft_config = LoraConfig(
        r=lora_config.get('r', 16),
        lora_alpha=lora_config.get('lora_alpha', 32),
        target_modules=lora_config.get('target_modules', [
            "q_proj", "v_proj", "k_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ]),
        lora_dropout=lora_config.get('lora_dropout', 0.05),
        bias=lora_config.get('bias', 'none'),
        task_type=TaskType.CAUSAL_LM,
    )

    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    # Prepare dataset
    def tokenize_function(sample):
        prompt = sample.get('prompt', '')
        completion = sample.get('completion', '')

        if not prompt and 'messages' in sample:
            messages = sample['messages']
            full_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
        else:
            full_text = prompt + "\n" + completion

        tokenized = tokenizer(
            full_text,
            truncation=True,
            max_length=config['model'].get('model_max_length', 4096),
            padding=False,
        )
        tokenized['labels'] = tokenized['input_ids'].copy()
        return tokenized

    train_dataset = Dataset.from_list(train_data)
    train_dataset = train_dataset.map(
        tokenize_function,
        remove_columns=train_dataset.column_names,
        desc="Tokenizing dataset",
    )

    # DeepSpeed config path
    ds_config = config['training'].get('deepspeed', None)
    if ds_config and not Path(ds_config).exists():
        # Try relative to project root
        ds_config = str(PROJECT_ROOT / ds_config)
        if not Path(ds_config).exists():
            ds_config = None

    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=config['training'].get('num_train_epochs', 2),
        per_device_train_batch_size=config['training'].get('per_device_train_batch_size', 2),
        gradient_accumulation_steps=config['training'].get('gradient_accumulation_steps', 8),
        learning_rate=config['training'].get('learning_rate', 1e-4),
        weight_decay=config['training'].get('weight_decay', 0.01),
        warmup_ratio=config['training'].get('warmup_ratio', 0.1),
        lr_scheduler_type=config['training'].get('lr_scheduler_type', 'cosine'),
        bf16=config['training'].get('bf16', True),
        gradient_checkpointing=config['training'].get('gradient_checkpointing', False),
        deepspeed=ds_config,
        logging_steps=config['training'].get('logging_steps', 10),
        save_steps=config['training'].get('save_steps', 200),
        save_total_limit=config['training'].get('save_total_limit', 3),
        seed=config['training'].get('seed', 42),
        dataloader_num_workers=config['training'].get('dataloader_num_workers', 4),
        remove_unused_columns=False,
        report_to="tensorboard",
        ddp_find_unused_parameters=False,
    )

    # Data collator
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        return_tensors="pt",
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )

    # Train
    trainer.train()

    # Save final model
    final_dir = Path(output_dir) / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    print(f"\nTraining complete! Model saved to {final_dir}")
    return trainer


def main():
    parser = argparse.ArgumentParser(
        description="Phase 4: Train repairer with GRPO",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # GRPO training with veRL
    python finetuning/scripts/train_repairer.py \\
        --config finetuning/configs/repairer_grpo.yaml \\
        --data finetuning/data/repairer_train.jsonl \\
        --method grpo

    # SFT baseline
    python finetuning/scripts/train_repairer.py \\
        --config finetuning/configs/repairer_grpo.yaml \\
        --data finetuning/data/repairer_train.jsonl \\
        --method sft
        """
    )

    parser.add_argument("--config", type=str, required=True,
                        help="Path to config YAML file")
    parser.add_argument("--data", type=str, required=True,
                        help="Path to training data JSONL")
    parser.add_argument("--model", type=str, default=None,
                        help="Override base model path")
    parser.add_argument("--output", type=str, default=None,
                        help="Override output directory")
    parser.add_argument("--method", type=str, default="grpo",
                        choices=["grpo", "sft"],
                        help="Training method")
    # DeepSpeed arguments
    parser.add_argument("--local_rank", type=int, default=-1,
                        help="Local rank for distributed training (set by DeepSpeed)")

    args = parser.parse_args()

    # Load config
    config = load_config(args.config)

    # Load data
    print(f"Loading training data from {args.data}...")
    train_data = load_jsonl_dataset(args.data)
    print(f"Loaded {len(train_data)} samples")

    # Set output directory
    output_dir = args.output or config['training']['output_dir']

    # Train
    if args.method == "grpo":
        run_verl_grpo_training(
            config=config,
            train_data=train_data,
            output_dir=output_dir,
            model_path=args.model,
        )
    else:
        run_sft_training(
            config=config,
            train_data=train_data,
            output_dir=output_dir,
            model_path=args.model,
        )

    print("\n" + "=" * 50)
    print("Phase 4 Complete!")
    print("Next step: Run Phase 5 for Evolution training")
    print("=" * 50)


if __name__ == "__main__":
    main()
