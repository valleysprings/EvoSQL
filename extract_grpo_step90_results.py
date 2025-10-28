#!/usr/bin/env python3
"""
Extract evaluation results from GRPO step90 log files.
"""

import re
import os
from pathlib import Path

def extract_execution_all(log_file):
    """Extract 'execution all' accuracy from files like dev_spider-qwen3B-4.log"""
    try:
        with open(log_file, 'r') as f:
            content = f.read()
            # Look for pattern like "execution            0.5806               0.4709               0.3333               0.2530               0.4391"
            # The last value is the "all" accuracy
            matches = re.findall(r'execution\s+((?:\d+\.\d+\s+)+)', content)
            if matches:
                # Get the last match and extract the last number from it
                last_match = matches[-1]
                numbers = re.findall(r'\d+\.\d+', last_match)
                if numbers:
                    return float(numbers[-1])  # Return the last number (execution all)
    except Exception as e:
        print(f"Error reading {log_file}: {e}")
    return None

def extract_pass_at_k(log_file):
    """Extract Pass@K accuracy from files like dev_spider-qwen3B-pass@4.log"""
    try:
        with open(log_file, 'r') as f:
            content = f.read()
            # Look for pattern like "Pass@4 Accuracy: 0.5000 (50.00%)"
            # There are multiple Pass@K values, we need the LAST one
            matches = re.findall(r'Pass@\d+ Accuracy:\s+(\d+\.\d+)', content)
            if matches:
                return float(matches[-1])  # Return the last match
    except Exception as e:
        print(f"Error reading {log_file}: {e}")
    return None

def extract_gre_at_k(log_file):
    """Extract greedy accuracy from gre.log files"""
    try:
        with open(log_file, 'r') as f:
            content = f.read()
            # Look for execution line and extract the last value
            matches = re.findall(r'execution\s+((?:\d+\.\d+\s+)+)', content)
            if matches:
                # Get the last match and extract the last number from it
                last_match = matches[-1]
                numbers = re.findall(r'\d+\.\d+', last_match)
                if numbers:
                    return float(numbers[-1])  # Return the last number (execution all)
    except Exception as e:
        print(f"Error reading {log_file}: {e}")
    return None

def main():
    base_dir = "/mnt/shared-storage-user/zhoujiawei/simple_pj_SQL/SQL-R2/eval/log/spider/grpo/step90"

    models = {
        'qwen3B': 'qwen_coder_rl_3b',
        'qwen7B': 'qwen_coder_rl_7b'
    }

    splits = ['dev', 'test']

    results = {}

    for model_key, model_name in models.items():
        results[model_name] = {}

        for split in splits:
            results[model_name][split] = {}

            # Extract maj@4, maj@8, maj@16 (from -4.log, -8.log, -16.log)
            for k in [4, 8, 16]:
                log_file = f"{base_dir}/{split}_spider-{model_key}-{k}.log"
                acc = extract_execution_all(log_file)
                results[model_name][split][f'maj@{k}'] = acc
                if acc:
                    print(f"✓ {model_name} {split} maj@{k}: {acc:.4f}")
                else:
                    print(f"✗ {model_name} {split} maj@{k}: NOT FOUND")

            # Extract PASS@1 (from pass@1.log)
            log_file = f"{base_dir}/{split}_spider-{model_key}-pass@1.log"
            acc = extract_pass_at_k(log_file)
            results[model_name][split]['PASS@1'] = acc
            if acc:
                print(f"✓ {model_name} {split} PASS@1: {acc:.4f}")
            else:
                print(f"✗ {model_name} {split} PASS@1: NOT FOUND")

            # Extract PASS@4, PASS@8, PASS@16 (from pass@k.log)
            for k in [4, 8, 16]:
                log_file = f"{base_dir}/{split}_spider-{model_key}-pass@{k}.log"
                acc = extract_pass_at_k(log_file)
                results[model_name][split][f'PASS@{k}'] = acc
                if acc:
                    print(f"✓ {model_name} {split} PASS@{k}: {acc:.4f}")
                else:
                    print(f"✗ {model_name} {split} PASS@{k}: NOT FOUND")

            # Extract gre@4, gre@8, gre@16 (from -gre.log)
            log_file = f"{base_dir}/{split}_spider-{model_key}-gre.log"
            acc = extract_gre_at_k(log_file)
            # Note: gre.log typically contains greedy decoding results
            # We'll label this as gre (greedy)
            results[model_name][split]['gre'] = acc
            if acc:
                print(f"✓ {model_name} {split} gre: {acc:.4f}")
            else:
                print(f"✗ {model_name} {split} gre: NOT FOUND")

    # Print formatted table
    print("\n" + "="*100)
    print("GRPO Step 90 - Spider Evaluation Results")
    print("="*100)

    # Header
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

    # Also create a markdown table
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
    main()
