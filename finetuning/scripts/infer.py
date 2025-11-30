#!/usr/bin/env python3
"""
Tensor Parallel inference script for SynSQL data.
Uses all specified GPUs for tensor parallelism (faster for large batches).

Usage:
    python finetuning/scripts/inference_simple.py \
        --model models/qwen3-4b \
        --input finetuning/data/inference_input.json \
        --output finetuning/data/predictions.json \
        --gpu-ids 0,1,2,3,4,5,6,7
"""

import os
import sys
import json
import re
import argparse
from pathlib import Path
from typing import List, Dict
from tqdm import tqdm


def parse_sql_from_response(response: str) -> str:
    """Extract SQL from model response."""
    pattern = r"```sql\s*(.*?)\s*```"
    sql_blocks = re.findall(pattern, response, re.DOTALL)

    if sql_blocks:
        return sql_blocks[-1].strip()

    # Fallback: try to find SELECT statement
    select_match = re.search(r'(SELECT\s+.*?)(?:;|\Z)', response, re.DOTALL | re.IGNORECASE)
    if select_match:
        return select_match.group(1).strip()

    return response.strip()


def run_inference(
    model_path: str,
    input_file: str,
    output_file: str,
    gpu_ids: str = "0",
    temperature: float = 0.8,
    n_samples: int = 1,
    max_tokens: int = 1024,
):
    """Run tensor parallel inference using multiple GPUs."""

    # Set GPU visibility
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu_ids
    gpu_list = [int(x.strip()) for x in gpu_ids.split(',')]
    num_gpus = len(gpu_list)

    print(f"Loading model from {model_path}...")
    print(f"Using {num_gpus} GPUs for tensor parallel: {gpu_ids}")

    # Import after setting CUDA_VISIBLE_DEVICES
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
    )

    # Determine stop tokens based on model
    model_lower = model_path.lower()
    if "qwen" in model_lower:
        stop_token_ids = [151645]  # Qwen stop token
    elif "deepseek" in model_lower:
        stop_token_ids = [32021]
    else:
        stop_token_ids = []

    # Load LLM with tensor parallelism
    llm = LLM(
        model=model_path,
        tensor_parallel_size=num_gpus,
        trust_remote_code=True,
        max_model_len=4096,
        gpu_memory_utilization=0.9,
    )

    # Sampling params
    sampling_params = SamplingParams(
        n=n_samples,
        temperature=temperature,
        max_tokens=max_tokens,
        stop_token_ids=stop_token_ids,
    )

    # Load input data
    print(f"Loading input from {input_file}...")
    with open(input_file, 'r') as f:
        input_data = json.load(f)
    total_samples = len(input_data)
    print(f"Loaded {total_samples} samples")

    # Prepare prompts
    print("Preparing prompts...")
    prompts = []
    for item in input_data:
        prompt = item.get('prompt', '')

        # Handle different prompt formats
        if isinstance(prompt, bytes):
            prompt = prompt.decode('utf-8', errors='ignore')
        elif isinstance(prompt, list):
            if all(isinstance(m, dict) for m in prompt):
                prompt = tokenizer.apply_chat_template(
                    prompt,
                    tokenize=False,
                    add_generation_prompt=True
                )
            else:
                prompt = '\n'.join(str(p) for p in prompt)

        # Apply chat template if needed
        if prompt and not prompt.startswith('<|'):
            chat_prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True
            )
            prompts.append(chat_prompt)
        else:
            prompts.append(prompt)

    # Generate
    print(f"Generating responses for {len(prompts)} prompts...")
    outputs = llm.generate(prompts, sampling_params)

    # Process results
    print("Processing results...")
    results = []
    for item, output in zip(input_data, outputs):
        responses = [o.text for o in output.outputs]
        sqls = [parse_sql_from_response(r) for r in responses]

        result = {
            'idx': item.get('idx', 0),
            'db_id': item.get('db_id', ''),
            'question': item.get('question', ''),
            'responses': responses,
            'pred_sqls': sqls,
            'pred_sql': sqls[0] if sqls else '',
        }
        results.append(result)

    # Save results
    print(f"Saving results to {output_file}...")
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"Done! Processed {len(results)} samples")
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Tensor Parallel inference for SynSQL data"
    )
    parser.add_argument("--model", type=str, required=True,
                        help="Model path")
    parser.add_argument("--input", type=str, required=True,
                        help="Input JSON file")
    parser.add_argument("--output", type=str, required=True,
                        help="Output JSON file")
    parser.add_argument("--gpu-ids", type=str, default="0",
                        help="Comma-separated GPU IDs (e.g., '0,1,2,3')")
    parser.add_argument("--num-gpus", type=int, default=None,
                        help="Number of GPUs (alternative to --gpu-ids)")
    parser.add_argument("--temperature", type=float, default=0.8,
                        help="Sampling temperature")
    parser.add_argument("--n-samples", type=int, default=1,
                        help="Number of samples per prompt")
    parser.add_argument("--max-tokens", type=int, default=1024,
                        help="Max tokens to generate")

    args = parser.parse_args()

    # Handle num-gpus as alternative to gpu-ids
    if args.num_gpus and args.gpu_ids == "0":
        args.gpu_ids = ','.join(str(i) for i in range(args.num_gpus))

    run_inference(
        model_path=args.model,
        input_file=args.input,
        output_file=args.output,
        gpu_ids=args.gpu_ids,
        temperature=args.temperature,
        n_samples=args.n_samples,
        max_tokens=args.max_tokens,
    )


if __name__ == "__main__":
    main()
