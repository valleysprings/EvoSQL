#!/usr/bin/env python3
"""
Generic script to extract evaluation results from log files.
Usage: python extract_results_generic.py <algorithm> <step>
Example: python extract_results_generic.py drgrpo step15
"""

import re
import os
import sys
from pathlib import Path

def extract_execution_all(log_file):
    """Extract 'execution all' accuracy from files like dev_spider-qwen3B-4.log"""
    try:
        with open(log_file, 'r') as f:
            content = f.read()
            matches = re.findall(r'execution\s+((?:\d+\.\d+\s+)+)', content)
            if matches:
                last_match = matches[-1]
                numbers = re.findall(r'\d+\.\d+', last_match)
                if numbers:
                    return float(numbers[-1])
    except Exception as e:
        print(f"Error reading {log_file}: {e}")
    return None

def extract_pass_at_k(log_file):
    """Extract Pass@K accuracy from files like dev_spider-qwen3B-pass@4.log"""
    try:
        with open(log_file, 'r') as f:
            content = f.read()
            matches = re.findall(r'Pass@\d+ Accuracy:\s+(\d+\.\d+)', content)
            if matches:
                return float(matches[-1])
    except Exception as e:
        print(f"Error reading {log_file}: {e}")
    return None

def extract_gre_at_k(log_file):
    """Extract greedy accuracy from gre.log files"""
    try:
        with open(log_file, 'r') as f:
            content = f.read()
            matches = re.findall(r'execution\s+((?:\d+\.\d+\s+)+)', content)
            if matches:
                last_match = matches[-1]
                numbers = re.findall(r'\d+\.\d+', last_match)
                if numbers:
                    return float(numbers[-1])
    except Exception as e:
        print(f"Error reading {log_file}: {e}")
    return None

def main(algorithm, step):
    base_dir = f"/mnt/shared-storage-user/zhoujiawei/simple_pj_SQL/SQL-R2/eval/log/spider/{algorithm}/{step}"

    if not os.path.exists(base_dir):
        print(f"Error: Directory {base_dir} does not exist!")
        return

    models = {
        'qwen3B': 'qwen_coder_rl_3b',
        'qwen7B': 'qwen_coder_rl_7b',
        'qwen3-4b': 'qwen3_coder_rl_4b',
        'qwen3-30b': 'qwen3_coder_rl_30b'
    }

    splits = ['dev', 'test']
    results = {}

    for model_key, model_name in models.items():
        results[model_name] = {}

        for split in splits:
            results[model_name][split] = {}

            # Extract maj@4, maj@8, maj@16
            for k in [4, 8, 16]:
                log_file = f"{base_dir}/{split}_spider-{model_key}-{k}.log"
                acc = extract_execution_all(log_file)
                results[model_name][split][f'maj@{k}'] = acc
                if acc:
                    print(f"✓ {model_name} {split} maj@{k}: {acc:.4f}")
                else:
                    print(f"✗ {model_name} {split} maj@{k}: NOT FOUND")

            # Extract PASS@1
            log_file = f"{base_dir}/{split}_spider-{model_key}-pass@1.log"
            acc = extract_pass_at_k(log_file)
            results[model_name][split]['PASS@1'] = acc
            if acc:
                print(f"✓ {model_name} {split} PASS@1: {acc:.4f}")
            else:
                print(f"✗ {model_name} {split} PASS@1: NOT FOUND")

            # Extract PASS@4, PASS@8, PASS@16
            for k in [4, 8, 16]:
                log_file = f"{base_dir}/{split}_spider-{model_key}-pass@{k}.log"
                acc = extract_pass_at_k(log_file)
                results[model_name][split][f'PASS@{k}'] = acc
                if acc:
                    print(f"✓ {model_name} {split} PASS@{k}: {acc:.4f}")
                else:
                    print(f"✗ {model_name} {split} PASS@{k}: NOT FOUND")

            # Extract gre
            log_file = f"{base_dir}/{split}_spider-{model_key}-gre.log"
            acc = extract_gre_at_k(log_file)
            results[model_name][split]['gre'] = acc
            if acc:
                print(f"✓ {model_name} {split} gre: {acc:.4f}")
            else:
                print(f"✗ {model_name} {split} gre: NOT FOUND")

    # Print formatted table
    print("\n" + "="*100)
    print(f"{algorithm.upper()} {step.upper()} - Spider Evaluation Results")
    print("="*100)

    metrics = ['maj@4', 'maj@8', 'maj@16', 'PASS@1', 'PASS@4', 'PASS@8', 'PASS@16', 'gre']

    for split in splits:
        print(f"\n{split.upper()} SET:")
        print("-" * 100)
        header = f"{'Model':<25} " + " ".join([f"{m:>10}" for m in metrics])
        print(header)
        print("-" * 100)

        for model_key, model_name in models.items():
            row = f"{model_name:<25}"
            for metric in metrics:
                val = results[model_name][split].get(metric)
                if val is not None:
                    row += f" {val:>10.4f}"
                else:
                    row += f" {'N/A':>10}"
            print(row)

    print("\n" + "="*100)

    # Markdown table
    print("\n\nMARKDOWN FORMAT:")
    print("="*100)

    for split in splits:
        print(f"\n### {split.upper()} SET\n")
        header = "| Model | " + " | ".join(metrics) + " |"
        separator = "|" + "|".join(["-" * 26] + ["-" * 11] * len(metrics)) + "|"
        print(header)
        print(separator)

        for model_key, model_name in models.items():
            row = f"| {model_name:<24} |"
            for metric in metrics:
                val = results[model_name][split].get(metric)
                if val is not None:
                    row += f" {val:>9.4f} |"
                else:
                    row += f" {'N/A':>9} |"
            print(row)

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python extract_results_generic.py <algorithm> <step>")
        print("Example: python extract_results_generic.py drgrpo step15")
        sys.exit(1)

    algorithm = sys.argv[1]
    step = sys.argv[2]
    main(algorithm, step)
