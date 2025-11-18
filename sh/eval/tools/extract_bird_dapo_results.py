#!/usr/bin/env python3
"""
Extract evaluation results from DAPO BIRD step15/step30 log files.
"""

import re
import os
from pathlib import Path

def extract_bird_metrics(log_file):
    """Extract all metrics from BIRD all_metrics.log file"""
    try:
        with open(log_file, 'r') as f:
            content = f.read()

            results = {}

            # Extract Greedy Search (this is PASS@1/acc)
            # Try both formats: "Greedy Search:" or "Greedy Search Accuracy:"
            greedy_match = re.search(r'Greedy Search(?:\s+Accuracy)?:\s+(\d+\.\d+)', content)
            if greedy_match:
                results['PASS@1'] = float(greedy_match.group(1))

            # Extract Major Voting - try to find the last occurrence of each
            maj4_matches = re.findall(r'Major Voting \(k=\s*4\)(?:\s+Accuracy)?:\s+(\d+\.\d+)', content)
            if maj4_matches:
                results['maj@4'] = float(maj4_matches[-1])

            maj8_matches = re.findall(r'Major Voting \(k=\s*8\)(?:\s+Accuracy)?:\s+(\d+\.\d+)', content)
            if maj8_matches:
                results['maj@8'] = float(maj8_matches[-1])

            maj16_matches = re.findall(r'Major Voting \(k=\s*16\)(?:\s+Accuracy)?:\s+(\d+\.\d+)', content)
            if maj16_matches:
                results['maj@16'] = float(maj16_matches[-1])

            # Extract Pass@K - find the last occurrence
            pass1_matches = re.findall(r'Pass@\s*1(?:\s+Accuracy)?:\s+(\d+\.\d+)', content)
            if pass1_matches:
                # Use the greedy value for PASS@1 if not already set
                if 'PASS@1' not in results:
                    results['PASS@1'] = float(pass1_matches[-1])

            pass4_matches = re.findall(r'Pass@\s*4(?:\s+Accuracy)?:\s+(\d+\.\d+)', content)
            if pass4_matches:
                results['PASS@4'] = float(pass4_matches[-1])

            pass8_matches = re.findall(r'Pass@\s*8(?:\s+Accuracy)?:\s+(\d+\.\d+)', content)
            if pass8_matches:
                results['PASS@8'] = float(pass8_matches[-1])

            pass16_matches = re.findall(r'Pass@\s*16(?:\s+Accuracy)?:\s+(\d+\.\d+)', content)
            if pass16_matches:
                results['PASS@16'] = float(pass16_matches[-1])

            return results

    except Exception as e:
        print(f"Error reading {log_file}: {e}")
    return {}

def extract_bird_step_results(step_num):
    """Extract results for a given step number"""
    base_dir = f"../../../eval/log/bird/dapo/step{step_num}"

    models = {
        'qwen3b': 'qwen_coder_rl_3b',
        'qwen7b': 'qwen_coder_rl_7b',
        'qwen3_4b': 'qwen3_4b',
        'qwen3_30b': 'qwen3_30b'
    }

    results = {}

    for model_key, model_name in models.items():
        log_file = f"{base_dir}/bird-{model_key}-all_metrics.log"
        results[model_name] = extract_bird_metrics(log_file)

        if results[model_name]:
            print(f"✓ Step{step_num} {model_name}: Found {len(results[model_name])} metrics")
        else:
            print(f"✗ Step{step_num} {model_name}: NOT FOUND")

    return results

def print_bird_combined_table(results_dict):
    """Print combined table for both steps"""
    models = {
        'qwen3b': 'qwen_coder_rl_3b',
        'qwen7b': 'qwen_coder_rl_7b',
        'qwen3_4b': 'qwen3_4b',
        'qwen3_30b': 'qwen3_30b'
    }

    print("\n" + "="*120)
    print(f"DAPO Results - BIRD Evaluation")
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
    print(f"\n### MARKDOWN FORMAT - BIRD\n")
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
    print("="*120)
    print("Extracting BIRD results...")
    print("="*120)

    print("\nExtracting Step 15 BIRD results...")
    results_bird = {}
    results_bird[15] = extract_bird_step_results(15)

    print("\nExtracting Step 30 BIRD results...")
    results_bird[30] = extract_bird_step_results(30)

    print_bird_combined_table(results_bird)

if __name__ == "__main__":
    main()
