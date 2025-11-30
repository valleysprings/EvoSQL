#!/usr/bin/env python3
"""
Phase 2: Train Clause-Level Error Detector with LoRA

Uses HuggingFace Transformers + PEFT for efficient LoRA training.

Usage:
    python finetuning/scripts/train_detector.py \
        --config finetuning/configs/detector_lora.yaml \
        --data finetuning/data/detector_train.jsonl

    # With custom model path
    python finetuning/scripts/train_detector.py \
        --config finetuning/configs/detector_lora.yaml \
        --data finetuning/data/detector_train.jsonl \
        --model /path/to/base/model \
        --output checkpoints/detector_v1
"""

import os
import sys
import json
import argparse
import yaml
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass, field

import torch
from datasets import Dataset, load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
    BitsAndBytesConfig,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType,
)

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def load_config(config_path: str) -> Dict:
    """Load YAML configuration file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def load_jsonl_dataset(file_path: str) -> Dataset:
    """Load dataset from JSONL file."""
    data = []
    with open(file_path, 'r') as f:
        for line in f:
            data.append(json.loads(line))
    return Dataset.from_list(data)


def format_instruction_sample(sample: Dict, tokenizer, max_length: int = 2048) -> Dict:
    """Format a single sample for instruction tuning."""

    # Build the prompt
    instruction = sample.get('instruction', '')
    input_text = sample.get('input', '')
    output_text = sample.get('output', '')

    # Use the tokenizer's chat template if available
    if hasattr(tokenizer, 'apply_chat_template'):
        messages = [
            {"role": "system", "content": instruction},
            {"role": "user", "content": input_text},
            {"role": "assistant", "content": output_text},
        ]
        full_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
    else:
        # Fallback to simple format
        full_text = f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n{output_text}"

    # Tokenize
    tokenized = tokenizer(
        full_text,
        truncation=True,
        max_length=max_length,
        padding=False,
        return_tensors=None,
    )

    # Create labels (mask the prompt part)
    # For simplicity, we use the full sequence as labels
    # In production, you might want to mask the instruction/input parts
    tokenized['labels'] = tokenized['input_ids'].copy()

    return tokenized


def create_dataset(
    train_file: str,
    eval_file: str,
    tokenizer,
    max_length: int = 2048,
) -> tuple:
    """Create training and evaluation datasets."""

    print(f"Loading training data from {train_file}...")
    train_data = load_jsonl_dataset(train_file)
    print(f"Loaded {len(train_data)} training samples")

    eval_data = None
    if eval_file and Path(eval_file).exists():
        print(f"Loading evaluation data from {eval_file}...")
        eval_data = load_jsonl_dataset(eval_file)
        print(f"Loaded {len(eval_data)} evaluation samples")

    # Tokenize datasets
    print("Tokenizing datasets...")

    def tokenize_function(sample):
        return format_instruction_sample(sample, tokenizer, max_length)

    train_dataset = train_data.map(
        tokenize_function,
        remove_columns=train_data.column_names,
        desc="Tokenizing train dataset",
    )

    eval_dataset = None
    if eval_data is not None:
        eval_dataset = eval_data.map(
            tokenize_function,
            remove_columns=eval_data.column_names,
            desc="Tokenizing eval dataset",
        )

    return train_dataset, eval_dataset


def setup_model_and_tokenizer(
    model_name: str,
    lora_config: Dict,
    use_4bit: bool = False,
    use_8bit: bool = False,
):
    """Setup model with LoRA adapters."""

    print(f"Loading model from {model_name}...")

    # Quantization config
    quantization_config = None
    if use_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    elif use_8bit:
        quantization_config = BitsAndBytesConfig(
            load_in_8bit=True,
        )

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load model (no device_map for distributed training with accelerate)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quantization_config,
        torch_dtype=torch.bfloat16 if not quantization_config else None,
        trust_remote_code=True,
    )

    # Prepare for k-bit training if using quantization
    if use_4bit or use_8bit:
        model = prepare_model_for_kbit_training(model)

    # Enable gradient checkpointing if configured (read from training config)
    # Note: This is called before get_peft_model, lora_config here is the dict from yaml
    # We'll check training config in the train function instead

    # Setup LoRA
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

    return model, tokenizer


def train(
    config: Dict,
    train_file: str,
    eval_file: str = None,
    model_path: str = None,
    output_dir: str = None,
    use_4bit: bool = False,
    use_8bit: bool = False,
):
    """Run training."""

    # Override with CLI args
    model_name = model_path or config['model']['base_model']
    output_dir = output_dir or config['training']['output_dir']

    # Setup model and tokenizer
    model, tokenizer = setup_model_and_tokenizer(
        model_name=model_name,
        lora_config=config['lora'],
        use_4bit=use_4bit,
        use_8bit=use_8bit,
    )

    # Enable gradient checkpointing if configured
    if config['training'].get('gradient_checkpointing', False):
        model.gradient_checkpointing_enable()
        print("Gradient checkpointing enabled")

    # Create datasets
    max_length = config['data'].get('max_seq_length', 2048)
    train_dataset, eval_dataset = create_dataset(
        train_file=train_file,
        eval_file=eval_file or config['data'].get('eval_file'),
        tokenizer=tokenizer,
        max_length=max_length,
    )

    # DeepSpeed config path
    ds_config = config['training'].get('deepspeed', None)
    if ds_config and not Path(ds_config).exists():
        ds_config = str(PROJECT_ROOT / ds_config)
        if not Path(ds_config).exists():
            ds_config = None

    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=config['training'].get('num_train_epochs', 3),
        per_device_train_batch_size=config['training'].get('per_device_train_batch_size', 4),
        per_device_eval_batch_size=config['training'].get('per_device_eval_batch_size', 4),
        gradient_accumulation_steps=config['training'].get('gradient_accumulation_steps', 4),
        learning_rate=config['training'].get('learning_rate', 2e-4),
        weight_decay=config['training'].get('weight_decay', 0.01),
        warmup_ratio=config['training'].get('warmup_ratio', 0.1),
        lr_scheduler_type=config['training'].get('lr_scheduler_type', 'cosine'),
        bf16=config['training'].get('bf16', True),
        fp16=config['training'].get('fp16', False),
        gradient_checkpointing=config['training'].get('gradient_checkpointing', False),
        deepspeed=ds_config,
        logging_steps=config['training'].get('logging_steps', 10),
        eval_strategy="steps" if eval_dataset else "no",
        eval_steps=config['training'].get('eval_steps', 100) if eval_dataset else None,
        save_steps=config['training'].get('save_steps', 100),
        save_total_limit=config['training'].get('save_total_limit', 3),
        seed=config['training'].get('seed', 42),
        dataloader_num_workers=config['training'].get('dataloader_num_workers', 4),
        remove_unused_columns=False,
        report_to="tensorboard",
        load_best_model_at_end=True if eval_dataset else False,
        metric_for_best_model="eval_loss" if eval_dataset else None,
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
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )

    # Train
    print("\n" + "=" * 50)
    print("Starting Training")
    print("=" * 50)
    print(f"Model: {model_name}")
    print(f"Output: {output_dir}")
    print(f"Train samples: {len(train_dataset)}")
    print(f"Eval samples: {len(eval_dataset) if eval_dataset else 0}")
    print("=" * 50 + "\n")

    trainer.train()

    # Save final model
    final_dir = Path(output_dir) / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    print(f"\nTraining complete! Model saved to {final_dir}")

    return trainer


def main():
    parser = argparse.ArgumentParser(
        description="Phase 2: Train detector with LoRA",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Basic training
    python finetuning/scripts/train_detector.py \\
        --config finetuning/configs/detector_lora.yaml \\
        --data finetuning/data/detector_train.jsonl

    # With quantization (4-bit)
    python finetuning/scripts/train_detector.py \\
        --config finetuning/configs/detector_lora.yaml \\
        --data finetuning/data/detector_train.jsonl \\
        --use-4bit

    # Custom model and output
    python finetuning/scripts/train_detector.py \\
        --config finetuning/configs/detector_lora.yaml \\
        --data finetuning/data/detector_train.jsonl \\
        --model /path/to/model \\
        --output checkpoints/detector_v1
        """
    )

    parser.add_argument("--config", type=str, required=True,
                        help="Path to config YAML file")
    parser.add_argument("--data", type=str, required=True,
                        help="Path to training data JSONL")
    parser.add_argument("--eval-data", type=str, default=None,
                        help="Path to evaluation data JSONL")
    parser.add_argument("--model", type=str, default=None,
                        help="Override base model path")
    parser.add_argument("--output", type=str, default=None,
                        help="Override output directory")
    parser.add_argument("--use-4bit", action="store_true",
                        help="Use 4-bit quantization")
    parser.add_argument("--use-8bit", action="store_true",
                        help="Use 8-bit quantization")
    # DeepSpeed arguments
    parser.add_argument("--local_rank", type=int, default=-1,
                        help="Local rank for distributed training (set by DeepSpeed)")

    args = parser.parse_args()

    # Load config
    config = load_config(args.config)

    # Train
    train(
        config=config,
        train_file=args.data,
        eval_file=args.eval_data,
        model_path=args.model,
        output_dir=args.output,
        use_4bit=args.use_4bit,
        use_8bit=args.use_8bit,
    )

    print("\n" + "=" * 50)
    print("Phase 2 Complete!")
    print("Next step: Run Phase 3 to build repairer training data")
    print("=" * 50)


if __name__ == "__main__":
    main()
