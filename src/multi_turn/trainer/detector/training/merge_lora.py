#!/usr/bin/env python3
"""
Merge LoRA adapter weights into base model.

Usage:
    python merge_lora.py --base models/qwen3-4b --adapter models/critic/qwen3-4b --output models/critic/qwen3-4b-merged
    python merge_lora.py --base models/qwen3-4b --adapter models/critic/qwen3-4b/checkpoint-432 --output models/critic/qwen3-4b-merged
"""

import argparse
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


def merge_lora(base_model_path: str, adapter_path: str, output_path: str, dtype: str = "bfloat16"):
    """
    Merge LoRA adapter into base model and save.

    Args:
        base_model_path: Path to base model
        adapter_path: Path to LoRA adapter (can be checkpoint dir)
        output_path: Path to save merged model
        dtype: Model dtype (bfloat16, float16, float32)
    """
    print("=" * 72)
    print("Merging LoRA adapter into base model")
    print("=" * 72)
    print(f"Base model: {base_model_path}")
    print(f"Adapter: {adapter_path}")
    print(f"Output: {output_path}")
    print(f"Dtype: {dtype}")
    print("=" * 72)

    # Set dtype
    torch_dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }.get(dtype, torch.bfloat16)

    # Load base model
    print("\n[1/4] Loading base model...")
    model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch_dtype,
        device_map="auto",
        trust_remote_code=True,
    )

    # Load tokenizer
    print("[2/4] Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        base_model_path,
        trust_remote_code=True,
    )

    # Load and merge adapter
    print("[3/4] Loading and merging adapter...")
    model = PeftModel.from_pretrained(model, adapter_path)
    model = model.merge_and_unload()

    # Save merged model
    print(f"[4/4] Saving merged model to {output_path}...")
    os.makedirs(output_path, exist_ok=True)
    model.save_pretrained(output_path, safe_serialization=True)
    tokenizer.save_pretrained(output_path)

    print("\n" + "=" * 72)
    print(f"Done! Merged model saved to: {output_path}")
    print("=" * 72)


def main():
    parser = argparse.ArgumentParser(description="Merge LoRA adapter into base model")
    parser.add_argument("--base", type=str, required=True, help="Path to base model")
    parser.add_argument("--adapter", type=str, required=True, help="Path to LoRA adapter")
    parser.add_argument("--output", type=str, required=True, help="Output path for merged model")
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32"])

    args = parser.parse_args()
    merge_lora(args.base, args.adapter, args.output, args.dtype)


if __name__ == "__main__":
    main()
