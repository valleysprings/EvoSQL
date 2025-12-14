#!/usr/bin/env python3
"""
Train SQL Critic/Detector Model.

This script trains a critic model that learns to:
1. Score SQL correctness accurately (instead of always giving high scores)
2. Identify which clause needs mutation/repair

The training data comes from build_critic_data.py output.

Usage:
    python src/sql-repair/detector/train_critic.py \
        --data data/critic_training/synsql_all_critic.jsonl \
        --model Qwen/Qwen2.5-3B \
        --output models/critic/synsql_critic

Training Modes:
    - SFT: Supervised fine-tuning to predict (score, target) from (question, sql, exec_result)
    - LoRA: Parameter-efficient fine-tuning with LoRA adapters
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field

# Add paths
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../..'))


@dataclass
class CriticTrainingConfig:
    """Configuration for critic model training."""
    # Data
    data_path: str = "data/critic_training/synsql_all_critic.jsonl"
    val_split: float = 0.1

    # Model
    model_name: str = "Qwen/Qwen2.5-3B"
    output_dir: str = "models/critic/synsql_critic"

    # Training
    num_epochs: int = 3
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-5
    warmup_ratio: float = 0.1
    max_length: int = 2048

    # LoRA (if using)
    use_lora: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05

    # Hardware
    bf16: bool = True
    gradient_checkpointing: bool = True


def load_training_data(data_path: str) -> List[Dict]:
    """Load training data from JSONL file."""
    data = []
    with open(data_path, 'r') as f:
        for line in f:
            try:
                entry = json.loads(line.strip())
                data.append(entry)
            except json.JSONDecodeError:
                continue
    return data


def format_critic_prompt(entry: Dict) -> str:
    """
    Format a training example into critic prompt format.

    Input format:
        Question: {question}
        SQL: {pred_sql}
        Execution Result: {exec_result}

    Output format:
        Score: {correct_score}
        Target: {correct_target}
        Analysis: {error_analysis}
    """
    prompt = f"""You are a SQL critic. Analyze the SQL query and determine:
1. A correctness score (1-10, where 10 is correct)
2. Which clause needs modification (SELECT, WHERE, JOIN, GROUP_BY, ORDER_BY, HAVING, FROM, NONE)

Question: {entry.get('question', '')}

SQL Query:
{entry.get('pred_sql', '')}

Execution Result:
{entry.get('exec_result', '(no result)')}

Analyze the SQL and provide your assessment:"""

    response = f"""Score: {entry.get('correct_score', 5)}
Target: {entry.get('correct_target', 'NONE')}"""

    # Add error analysis if available
    error_analysis = entry.get('error_analysis', {})
    if error_analysis and error_analysis.get('errors'):
        errors = error_analysis['errors']
        error_desc = "; ".join([
            f"{e.get('clause', 'UNKNOWN')}: {e.get('description', 'unknown error')}"
            for e in errors[:3]  # Limit to 3 errors
        ])
        response += f"\nErrors: {error_desc}"

    return prompt, response


def prepare_dataset(data: List[Dict], tokenizer, max_length: int = 2048):
    """Prepare dataset for training."""
    from datasets import Dataset

    formatted_data = []
    for entry in data:
        prompt, response = format_critic_prompt(entry)
        formatted_data.append({
            'prompt': prompt,
            'response': response,
            'text': f"{prompt}\n\n{response}",
        })

    return Dataset.from_list(formatted_data)


def train_with_transformers(config: CriticTrainingConfig):
    """Train using HuggingFace Transformers + TRL."""
    try:
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            TrainingArguments,
            Trainer,
            DataCollatorForLanguageModeling,
        )
        from datasets import Dataset
    except ImportError as e:
        print(f"Error: Missing required packages. Please install:")
        print("  pip install transformers datasets trl peft")
        raise e

    print(f"Loading model: {config.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(config.model_name, trust_remote_code=True)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load data
    print(f"Loading training data from: {config.data_path}")
    data = load_training_data(config.data_path)
    print(f"Loaded {len(data)} training examples")

    if not data:
        print("Error: No training data found")
        return

    # Split train/val
    val_size = int(len(data) * config.val_split)
    train_data = data[val_size:]
    val_data = data[:val_size]
    print(f"Train: {len(train_data)}, Val: {len(val_data)}")

    # Prepare datasets
    train_dataset = prepare_dataset(train_data, tokenizer, config.max_length)
    val_dataset = prepare_dataset(val_data, tokenizer, config.max_length)

    # Tokenize
    def tokenize_function(examples):
        return tokenizer(
            examples['text'],
            truncation=True,
            max_length=config.max_length,
            padding='max_length',
        )

    train_dataset = train_dataset.map(tokenize_function, batched=True, remove_columns=['prompt', 'response', 'text'])
    val_dataset = val_dataset.map(tokenize_function, batched=True, remove_columns=['prompt', 'response', 'text'])

    # Load model
    model_kwargs = {
        'trust_remote_code': True,
        'torch_dtype': 'auto',
    }

    if config.gradient_checkpointing:
        model_kwargs['use_cache'] = False

    model = AutoModelForCausalLM.from_pretrained(config.model_name, **model_kwargs)

    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    # Apply LoRA if configured
    if config.use_lora:
        try:
            from peft import LoraConfig, get_peft_model, TaskType

            lora_config = LoraConfig(
                r=config.lora_r,
                lora_alpha=config.lora_alpha,
                lora_dropout=config.lora_dropout,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                task_type=TaskType.CAUSAL_LM,
            )
            model = get_peft_model(model, lora_config)
            model.print_trainable_parameters()
        except ImportError:
            print("Warning: peft not installed, training full model")
            config.use_lora = False

    # Training arguments
    training_args = TrainingArguments(
        output_dir=config.output_dir,
        num_train_epochs=config.num_epochs,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        warmup_ratio=config.warmup_ratio,
        bf16=config.bf16,
        logging_steps=10,
        save_strategy="epoch",
        evaluation_strategy="epoch",
        load_best_model_at_end=True,
        report_to="none",
    )

    # Data collator
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
    )

    # Train
    print("Starting training...")
    trainer.train()

    # Save
    print(f"Saving model to: {config.output_dir}")
    trainer.save_model(config.output_dir)
    tokenizer.save_pretrained(config.output_dir)

    # Save config
    config_path = Path(config.output_dir) / "critic_config.json"
    with open(config_path, 'w') as f:
        json.dump(vars(config), f, indent=2)

    print("Training completed!")


def main():
    parser = argparse.ArgumentParser(description="Train SQL Critic Model")

    # Data
    parser.add_argument('--data', type=str, default="data/critic_training/synsql_all_critic.jsonl",
                        help='Path to training data JSONL file')
    parser.add_argument('--val-split', type=float, default=0.1,
                        help='Validation split ratio')

    # Model
    parser.add_argument('--model', type=str, default="Qwen/Qwen2.5-3B",
                        help='Base model name or path')
    parser.add_argument('--output', type=str, default="models/critic/synsql_critic",
                        help='Output directory for trained model')

    # Training
    parser.add_argument('--epochs', type=int, default=3,
                        help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=4,
                        help='Batch size per device')
    parser.add_argument('--grad-accum', type=int, default=4,
                        help='Gradient accumulation steps')
    parser.add_argument('--lr', type=float, default=2e-5,
                        help='Learning rate')
    parser.add_argument('--max-length', type=int, default=2048,
                        help='Maximum sequence length')

    # LoRA
    parser.add_argument('--no-lora', action='store_true',
                        help='Disable LoRA, train full model')
    parser.add_argument('--lora-r', type=int, default=16,
                        help='LoRA rank')
    parser.add_argument('--lora-alpha', type=int, default=32,
                        help='LoRA alpha')

    args = parser.parse_args()

    # Build config
    config = CriticTrainingConfig(
        data_path=args.data,
        val_split=args.val_split,
        model_name=args.model,
        output_dir=args.output,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        max_length=args.max_length,
        use_lora=not args.no_lora,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
    )

    print("=" * 60)
    print("SQL Critic Training")
    print("=" * 60)
    print(f"Data: {config.data_path}")
    print(f"Model: {config.model_name}")
    print(f"Output: {config.output_dir}")
    print(f"LoRA: {config.use_lora}")
    print("=" * 60)

    train_with_transformers(config)


if __name__ == '__main__':
    main()
