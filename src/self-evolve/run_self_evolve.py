"""
Complete self-evolve script with integrated dataset loaders and evaluation.

Usage:
    python src/self-evolve/run_self_evolve.py \
        --model Qwen/Qwen3-4B-Instruct-2507 \
        --dataset lcb \
        --output results/self-evolve/qwen3-4b \
        --K 8 \
        --M 4 \
        --T 5 \
        --context-window 1 \
        --temperature 1.0 \
        --max-tokens 8192 \
        --tp-size 4 \
        --seed 1234
"""

import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from concurrent.futures import ProcessPoolExecutor
from typing import List, Dict, Any, Optional
import argparse
import json
import re
import random
import numpy as np
from pathlib import Path
from tqdm import tqdm
import pickle
import datasets

# Import evaluation function
try:
    from rewards.code import compute_score
except ImportError:
    print("Warning: Could not import compute_score from rewards.code")
    compute_score = None

# Import self_aggregation module
from self_aggregation import (
    self_evolve_loop,
    aggregate_prompt,
    build_prompt,
    uniform_sample,
    manage_context_window,
)


# ========== Dataset Loaders (from eval_code.py) ==========

def lcb(version='v6', gpu_id=None, num_gpus=None):
    """LiveCodeBench dataset loader."""
    import zlib
    import base64

    def process_fn(example):
        prompt = "You will be given a question (problem specification) and will generate a correct Python program that matches the specification and passes all tests.\n\n"
        prompt += f"Question:\n{example['question_content']}"
        if len(example['starter_code']):
            instruction = f"You will use the following starter code to write the solution to the problem and enclose your code within delimiters.\n"
            instruction += f"```python\n{example['starter_code']}\n```\n\n"
        else:
            instruction = f"Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test on the sample inputs). Enclose your code within delimiters as follows. Ensure that when the python program runs, it reads the inputs, runs the algorithm and writes output to STDOUT.\n\n"
            instruction += f"```python\n# YOUR CODE HERE\n```"

        public_test_cases = json.loads(example.get('public_test_cases', '[]'))
        private_test_cases = example.get('private_test_cases', '[]')
        try:
            private_test_cases = json.loads(private_test_cases)
        except:
            try:
                private_test_cases = json.loads(
                    pickle.loads(
                        zlib.decompress(
                            base64.b64decode(private_test_cases.encode("utf-8"))
                        )
                    )
                )
            except:
                private_test_cases = []

        eval_types = ["call" if r['testtype'] == "functional" else "stdio" for r in public_test_cases] + \
                     ["call" if r['testtype'] == "functional" else "stdio" for r in private_test_cases]
        inputs = [r['input'] for r in public_test_cases] + [r['input'] for r in private_test_cases]
        outputs = [r['output'] for r in public_test_cases] + [r['output'] for r in private_test_cases]
        metadata = json.loads(example.get('metadata', '{}'))

        assert all(x == eval_types[0] for x in eval_types), "Evaluation is a mix of both!"

        return {
            "prompt": prompt,
            'ground_truth': {
                'eval_type': eval_types[0],
                "fn_name": metadata.get("func_name", None),
                'input_output': {
                    "inputs": inputs,
                    "outputs": outputs
                }
            },
            "instruction": instruction
        }

    if version == 'v6':
        data_files = [
            'data/livecodebench/test.jsonl',
            'data/livecodebench/test2.jsonl',
            'data/livecodebench/test3.jsonl',
            'data/livecodebench/test4.jsonl',
            'data/livecodebench/test5.jsonl',
            'data/livecodebench/test6.jsonl',
        ]
        print("Loading LiveCodeBench v6 (test.jsonl through test6.jsonl)")
    else:
        data_files = ['data/livecodebench_raw/test.jsonl']
        print(f"Loading LiveCodeBench from: {data_files[0]}")

    dataset = datasets.load_dataset('json', data_files=data_files, split='train')
    dataset = dataset.sort("question_id")

    if gpu_id is not None and num_gpus is not None:
        total = len(dataset)
        chunk_size = (total + num_gpus - 1) // num_gpus
        start_idx = gpu_id * chunk_size
        end_idx = min((gpu_id + 1) * chunk_size, total)
        dataset = dataset.select(range(start_idx, end_idx))
        print(f"GPU {gpu_id}/{num_gpus}: Processing samples {start_idx}-{end_idx} ({len(dataset)} problems)")

    data = []
    for example in tqdm(dataset, desc="Processing LiveCodeBench"):
        data.append(process_fn(example))

    print(f"Loaded {len(data)} problems from LiveCodeBench")
    return data


def mbpp(split='test', gpu_id=None, num_gpus=None):
    """MBPP dataset loader."""
    def process_fn(example):
        illustrative_tests = '\n'.join(example['test_list'][:3])
        test_cases = example['test_list'] + example['challenge_test_list']
        test_cases = [example['test_setup_code'] + "\n" + case for case in test_cases]

        instruction = (
            "Reason about the problem and any base cases before writing the code. "
            "You must return the implementation code in the following format:\n"
            "```python\n"
            "<CODE GOES HERE>\n"
            "```\n\n"
        )

        prompt = example["text"] + "\n\n" + "Your code should satisfy these tests:\n\n" + illustrative_tests
        return {
            "prompt": prompt,
            'ground_truth': {
                'input_output': {
                    "inputs": test_cases,
                    "outputs": [None for _ in test_cases]
                },
                'eval_type': 'assert',
            },
            "instruction": instruction
        }

    dataset = datasets.load_from_disk("data/mbpp")[split]

    if gpu_id is not None and num_gpus is not None:
        total = len(dataset)
        chunk_size = (total + num_gpus - 1) // num_gpus
        start_idx = gpu_id * chunk_size
        end_idx = min((gpu_id + 1) * chunk_size, total)
        dataset = dataset.select(range(start_idx, end_idx))
        print(f"GPU {gpu_id}/{num_gpus}: Processing samples {start_idx}-{end_idx} ({len(dataset)} problems)")

    data = []
    for example in tqdm(dataset, desc="Processing MBPP"):
        data.append(process_fn(example))

    print(f"Loaded {len(data)} problems from MBPP")
    return data


def he(gpu_id=None, num_gpus=None):
    """HumanEval dataset loader."""
    def process_fn(example):
        prompt = "You will be given a code outline and will generate a correct Python program that matches the specification and passes all tests.\n\n" + \
                 f"```python\n{example['prompt']}\n```\n\n"
        instruction = (
            "Reason about the problem and any base cases before writing the code. "
            "You must return the implementation code in the following format:\n"
            "```python\n"
            "<CODE GOES HERE>\n"
            "```\n\n"
        )

        return {
            "prompt": prompt,
            'ground_truth': {
                'eval_type': 'assert',
                'input_output': {
                    "inputs": [example['test'] + "\n\n" + "check(" + example['entry_point'] + ')'],
                    "outputs": [None]
                }
            },
            "instruction": instruction
        }

    dataset = datasets.load_from_disk('data/humaneval')['test']

    if gpu_id is not None and num_gpus is not None:
        total = len(dataset)
        chunk_size = (total + num_gpus - 1) // num_gpus
        start_idx = gpu_id * chunk_size
        end_idx = min((gpu_id + 1) * chunk_size, total)
        dataset = dataset.select(range(start_idx, end_idx))
        print(f"GPU {gpu_id}/{num_gpus}: Processing samples {start_idx}-{end_idx} ({len(dataset)} problems)")

    data = []
    for example in tqdm(dataset, desc="Processing HumanEval"):
        data.append(process_fn(example))

    print(f"Loaded {len(data)} problems from HumanEval")
    return data


def main():
    parser = argparse.ArgumentParser(description="Self-Evolve with Self-Aggregation")

    # Model and dataset
    parser.add_argument("--model", type=str, required=True, help="Model name or path")
    parser.add_argument("--dataset", type=str, default="lcb", choices=["lcb", "mbpp", "he"])
    parser.add_argument("--lcb-version", type=str, default='v6', help="LiveCodeBench version")

    # Output
    parser.add_argument("--output", type=str, required=True, help="Output directory")

    # Self-evolve hyperparameters
    parser.add_argument("--K", type=int, default=8, help="Number of rollouts per iteration")
    parser.add_argument("--M", type=int, default=4, help="Number of samples for aggregation")
    parser.add_argument("--T", type=int, default=5, help="Number of iterations")
    parser.add_argument("--context-window", type=int, default=1,
                       help="Context window: 1=Markovian, >1=multi-step, -1=full history")

    # Generation parameters
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=8192)

    # Model parameters
    parser.add_argument("--tp-size", type=int, default=4, help="Tensor parallel size")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--seed", type=int, default=1234)

    # Data parallel
    parser.add_argument("--gpu-id", type=int, default=None, help="GPU ID for data parallel")
    parser.add_argument("--num-gpus", type=int, default=None, help="Total number of GPUs")

    # Resume
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint")

    args = parser.parse_args()

    # Select dataset loader
    if args.dataset == 'lcb':
        dataset_loader = lcb
        dataset_kwargs = {
            'version': args.lcb_version,
            'gpu_id': args.gpu_id,
            'num_gpus': args.num_gpus
        }
    elif args.dataset == 'mbpp':
        dataset_loader = mbpp
        dataset_kwargs = {
            'gpu_id': args.gpu_id,
            'num_gpus': args.num_gpus
        }
    elif args.dataset == 'he':
        dataset_loader = he
        dataset_kwargs = {
            'gpu_id': args.gpu_id,
            'num_gpus': args.num_gpus
        }

    # Check if compute_score is available
    if compute_score is None:
        print("Warning: compute_score not available, running without evaluation")
        evaluator_fn = None
    else:
        evaluator_fn = compute_score

    # Run self-evolve
    self_evolve_loop(
        model_name=args.model,
        dataset_loader=dataset_loader,
        output_dir=args.output,
        K=args.K,
        M=args.M,
        T=args.T,
        context_window=args.context_window,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        tp_size=args.tp_size,
        dtype=args.dtype,
        seed=args.seed,
        evaluator_fn=evaluator_fn,
        resume=args.resume,
        **dataset_kwargs
    )


if __name__ == "__main__":
    main()
