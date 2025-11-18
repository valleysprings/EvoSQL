#!/usr/bin/env python3
"""
Extract evaluation results from DAPO step15/step30 log files.
"""

import re
import os
from pathlib import Path

def extract_execution_all(log_file):
    """Extract 'execution all' accuracy from files like dev_spider-qwen3_4b-4.log"""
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
    """Extract Pass@K accuracy from files like dev_spider-qwen3_4b-pass@4.log"""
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

def extract_step_results(step_num, split='dev'):
    """Extract results for a given step number and split"""
    base_dir = f"../../../eval/log/spider/dapo/step{step_num}"

    models = {
        'qwen3b': 'qwen_coder_rl_3b',
        'qwen7b': 'qwen_coder_rl_7b',
        'qwen3_4b': 'qwen3_4b',
        'qwen3_30b': 'qwen3_30b'
    }

    results = {}

    for model_key, model_name in models.items():
        results[model_name] = {}

        # Extract maj@4, maj@8, maj@16 (from -4.log, -8.log, -16.log)
        for k in [4, 8, 16]:
            log_file = f"{base_dir}/{split}_spider-{model_key}-{k}.log"
            acc = extract_execution_all(log_file)
            results[model_name][f'maj@{k}'] = acc
            if acc:
                print(f"✓ Step{step_num} {split} {model_name} maj@{k}: {acc:.4f}")
            else:
                print(f"✗ Step{step_num} {split} {model_name} maj@{k}: NOT FOUND")

        # Extract PASS@1 (from pass@1.log) - but note user said this should be gre
        # Extract gre (from -gre.log) and use it as PASS@1/acc
        log_file = f"{base_dir}/{split}_spider-{model_key}-gre.log"
        acc = extract_gre_at_k(log_file)
        results[model_name]['PASS@1'] = acc
        if acc:
            print(f"✓ Step{step_num} {split} {model_name} PASS@1/acc (gre): {acc:.4f}")
        else:
            print(f"✗ Step{step_num} {split} {model_name} PASS@1/acc (gre): NOT FOUND")

        # Extract PASS@4, PASS@8, PASS@16 (from pass@k.log)
        for k in [4, 8, 16]:
            log_file = f"{base_dir}/{split}_spider-{model_key}-pass@{k}.log"
            acc = extract_pass_at_k(log_file)
            results[model_name][f'PASS@{k}'] = acc
            if acc:
                print(f"✓ Step{step_num} {split} {model_name} PASS@{k}: {acc:.4f}")
            else:
                print(f"✗ Step{step_num} {split} {model_name} PASS@{k}: NOT FOUND")

    return results

def print_combined_table(results_dict, split='dev'):
    """Print combined table for both steps"""
    models = {
        'qwen3b': 'qwen_coder_rl_3b',
        'qwen7b': 'qwen_coder_rl_7b',
        'qwen3_4b': 'qwen3_4b',
        'qwen3_30b': 'qwen3_30b'
    }

    print("\n" + "="*120)
    print(f"DAPO Results - Spider Evaluation ({split.upper()} SET)")
    print("="*120)

    # Header
    metrics = ['maj@4', 'maj@8', 'maj@16', 'PASS@1/acc', 'PASS@4', 'PASS@8', 'PASS@16']

    header = f"{'Episode':<10} {'Model':<20} " + " ".join([f"{m:>12}" for m in metrics])
    print(header)
    print("-" * 120)

    for step_num in [15, 30]:
        for model_key, model_name in models.items():
            row = f"{step_num:<10} {model_name:<20}"
            results = results_dict[step_num]
            for metric in metrics:
                if metric == 'PASS@1/acc':
                    val = results[model_name].get('PASS@1')
                else:
                    val = results[model_name].get(metric)
                if val is not None:
                    row += f" {val:>12.4f}"
                else:
                    row += f" {'N/A':>12}"
            print(row)

    print("="*120)

    # Also create a markdown table
    print(f"\n### MARKDOWN FORMAT - {split.upper()} SET\n")
    header = "| Episode | Model | " + " | ".join(metrics) + " |"
    separator = "|" + "|".join(["-" * 10, "-" * 21] + ["-" * 13] * len(metrics)) + "|"
    print(header)
    print(separator)

    for step_num in [15, 30]:
        for model_key, model_name in models.items():
            row = f"| {step_num:<8} | {model_name:<19} |"
            results = results_dict[step_num]
            for metric in metrics:
                if metric == 'PASS@1/acc':
                    val = results[model_name].get('PASS@1')
                else:
                    val = results[model_name].get(metric)
                if val is not None:
                    row += f" {val:>11.4f} |"
                else:
                    row += f" {'N/A':>11} |"
            print(row)

def main():
    # Process DEV set
    print("="*120)
    print("Extracting DEV SET results...")
    print("="*120)

    print("\nExtracting Step 15 DEV results...")
    results_dev = {}
    results_dev[15] = extract_step_results(15, 'dev')

    print("\nExtracting Step 30 DEV results...")
    results_dev[30] = extract_step_results(30, 'dev')

    print_combined_table(results_dev, 'dev')

    # Process TEST set
    print("\n\n" + "="*120)
    print("Extracting TEST SET results...")
    print("="*120)

    print("\nExtracting Step 15 TEST results...")
    results_test = {}
    results_test[15] = extract_step_results(15, 'test')

    print("\nExtracting Step 30 TEST results...")
    results_test[30] = extract_step_results(30, 'test')

    print_combined_table(results_test, 'test')

if __name__ == "__main__":
    main()
