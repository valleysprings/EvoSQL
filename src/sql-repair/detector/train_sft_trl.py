#!/usr/bin/env python3
"""
Train SQL Critic with SFT using HuggingFace TRL (no LlamaFactory dependency).

Usage:
    python src/sql-repair/detector/train_sft_trl.py \
        --data data/critic-train/qwen3-4b/sft/train.json \
        --model models/qwen3-4b \
        --output models/critic/qwen3-4b
"""

import os
import sys
import json
import argparse
from pathlib import Path

import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTTrainer, SFTConfig


def load_data(data_path: str):
    """Load training data from JSON file."""
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # Convert to conversation format for TRL
    formatted = []
    for item in data:
        conversations = item.get('conversations', [])
        if len(conversations) >= 3:
            text = ""
            for msg in conversations:
                role = msg['role']
                content = msg['content']
                if role == 'system':
                    text += f"<|im_start|>system\n{content}<|im_end|>\n"
                elif role == 'user':
                    text += f"<|im_start|>user\n{content}<|im_end|>\n"
                elif role == 'assistant':
                    text += f"<|im_start|>assistant\n{content}<|im_end|>\n"
            formatted.append({'text': text})

    return Dataset.from_list(formatted)


def main():
    parser = argparse.ArgumentParser(description="Train SQL Critic with TRL SFT")
    parser.add_argument('--data', type=str, required=True, help='Training data JSON')
    parser.add_argument('--val-data', type=str, default=None, help='Validation data JSON')
    parser.add_argument('--model', type=str, required=True, help='Base model path')
    parser.add_argument('--output', type=str, required=True, help='Output directory')
    parser.add_argument('--epochs', type=int, default=3, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=2, help='Batch size per device')
    parser.add_argument('--grad-accum', type=int, default=8, help='Gradient accumulation steps')
    parser.add_argument('--lr', type=float, default=2e-5, help='Learning rate')
    parser.add_argument('--max-length', type=int, default=2048, help='Max sequence length')
    parser.add_argument('--lora-r', type=int, default=64, help='LoRA rank')
    parser.add_argument('--lora-alpha', type=int, default=128, help='LoRA alpha')
    parser.add_argument('--no-lora', action='store_true', help='Disable LoRA')

    args = parser.parse_args()

    print("=" * 60)
    print("SQL Critic SFT Training (TRL)")
    print("=" * 60)
    print(f"Model: {args.model}")
    print(f"Data: {args.data}")
    print(f"Output: {args.output}")
    print(f"LoRA: {not args.no_lora}")
    print("=" * 60)

    # Load tokenizer
    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load data
    print(f"\nLoading data from {args.data}...")
    train_dataset = load_data(args.data)
    print(f"Loaded {len(train_dataset)} training examples")

    eval_dataset = None
    if args.val_data:
        eval_dataset = load_data(args.val_data)
        print(f"Loaded {len(eval_dataset)} validation examples")

    # Load model
    print(f"\nLoading model from {args.model}...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    # Apply LoRA
    if not args.no_lora:
        print("\nApplying LoRA...")
        lora_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            task_type=TaskType.CAUSAL_LM,
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

    # Training config
    training_args = SFTConfig(
        output_dir=args.output,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        bf16=True,
        logging_steps=10,
        save_strategy="epoch",
        eval_strategy="epoch" if eval_dataset else "no",
        save_total_limit=3,
        max_seq_length=args.max_length,
        dataset_text_field="text",
        report_to="none",
    )

    # Trainer
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
    )

    # Train
    print("\nStarting training...")
    trainer.train()

    # Save
    print(f"\nSaving model to {args.output}...")
    trainer.save_model(args.output)
    tokenizer.save_pretrained(args.output)

    print("\n" + "=" * 60)
    print("Training completed!")
    print("=" * 60)


if __name__ == '__main__':
    main()
