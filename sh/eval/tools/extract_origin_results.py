#!/usr/bin/env python3
"""
Extract results from origin Spider evaluation logs and generate comparison tables.
"""

import os
import re
from pathlib import Path
from typing import Dict, Optional


def extract_accuracy_from_log(log_file: str) -> Optional[float]:
    """
    Extract execution accuracy from a log file.

    For major voting files (4, 8, 16, gre): extracts "execution" accuracy (all column)
    For pass@k files: extracts "Pass@k Accuracy"

    Args:
        log_file: Path to the log file

    Returns:
        Execution accuracy as a float, or None if not found
    """
    if not os.path.exists(log_file):
        return None

    try:
        with open(log_file, 'r') as f:
            content = f.read()

        # Check if this is a pass@k file
        if 'pass@' in log_file.lower():
            # Look for Pass@k Accuracy line
            # Format: Pass@4 Accuracy: 0.9139 (91.39%)
            pattern = r'Pass@\d+\s+Accuracy:\s+([\d.]+)'
            match = re.search(pattern, content)

            if match:
                accuracy = float(match.group(1))
                return accuracy
        else:
            # Look for the "execution" line under "EXECUTION ACCURACY"
            # Format: execution            0.9355               0.9013               0.8218               0.6566               0.8569
            # We want the last column (all difficulty levels)
            matches = re.findall(r'execution\s+((?:\d+\.\d+\s+)+)', content)
            if matches:
                last_match = matches[-1]
                numbers = re.findall(r'\d+\.\d+', last_match)
                if numbers:
                    return float(numbers[-1])

        return None
    except Exception as e:
        print(f"Error reading {log_file}: {e}")
        return None


def get_model_directory_mapping():
    """Map model names to their directory names and log file prefixes."""
    return {
        'qwen_coder_3b': ('qwen3B', 'qwen3B'),
        'qwen_coder_7b': ('qwen7B', 'qwen7B'),
        'omni_7b': ('omni7B', 'omni7B'),
        'SQLR1-3b': ('sql3B', 'sql3B'),
        'SQLR1-7b': ('sql7B', 'sql7B'),
        'qwen3-4b': ('qwen3_4b', 'qwen3-4b'),  # directory uses _, file uses -
        'qwen3-30b': ('qwen3_30b', 'qwen3-30b'),  # directory uses _, file uses -
        'gpt-oss-20b': ('gptoss20b', 'gptoss20b')
    }


def get_metric_file_mapping():
    """Map metric names to their file suffixes."""
    return {
        'maj@4': '4',
        'maj@8': '8',
        'maj@16': '16',
        'greedy': 'gre',
        'PASS@4': 'pass@4',
        'PASS@8': 'pass@8',
        'PASS@16': 'pass@16'
    }


def extract_all_results(base_dir: str, split: str = 'dev') -> Dict[str, Dict[str, Optional[float]]]:
    """
    Extract all results for a given split (dev or test).

    Args:
        base_dir: Base directory containing model subdirectories
        split: Either 'dev' or 'test'

    Returns:
        Dictionary mapping model names to their metrics
    """
    model_mapping = get_model_directory_mapping()
    metric_mapping = get_metric_file_mapping()

    results = {}

    for model_name, (dir_name, file_prefix) in model_mapping.items():
        model_dir = os.path.join(base_dir, dir_name)
        model_results = {}

        for metric_name, file_suffix in metric_mapping.items():
            log_file = os.path.join(model_dir, f"{split}_spider-{file_prefix}-{file_suffix}.log")
            accuracy = extract_accuracy_from_log(log_file)
            model_results[metric_name] = accuracy

        results[model_name] = model_results

    return results


def format_accuracy(value: Optional[float]) -> str:
    """Format accuracy value for display."""
    if value is None:
        return "N/A"
    return f"{value:.4f}"


def generate_table(results: Dict[str, Dict[str, Optional[float]]], split: str):
    """
    Generate and print a formatted table.

    Args:
        results: Dictionary of model results
        split: Either 'dev' or 'test'
    """
    print(f"\n{'='*80}")
    print(f"Spider {split.upper()} Dataset - Origin Model Results")
    print(f"{'='*80}\n")

    # Define column headers
    headers = ['Model', 'maj@4', 'maj@8', 'maj@16', 'PASS@1 / greedy', 'PASS@4', 'PASS@8', 'PASS@16']

    # Calculate column widths
    col_widths = [max(len(h), 20) for h in headers]

    # Print header
    header_line = ' | '.join(f"{h:<{col_widths[i]}}" for i, h in enumerate(headers))
    print(header_line)
    print('-' * len(header_line))

    # Print data rows
    model_order = [
        'qwen_coder_3b',
        'qwen_coder_7b',
        'omni_7b',
        'SQLR1-3b',
        'SQLR1-7b',
        'qwen3-4b',
        'qwen3-30b',
        'gpt-oss-20b'
    ]

    for model in model_order:
        if model in results:
            model_data = results[model]
            row = [
                model,
                format_accuracy(model_data.get('maj@4')),
                format_accuracy(model_data.get('maj@8')),
                format_accuracy(model_data.get('maj@16')),
                format_accuracy(model_data.get('greedy')),
                format_accuracy(model_data.get('PASS@4')),
                format_accuracy(model_data.get('PASS@8')),
                format_accuracy(model_data.get('PASS@16'))
            ]
            row_line = ' | '.join(f"{val:<{col_widths[i]}}" for i, val in enumerate(row))
            print(row_line)

    print()


def main():
    """Main function to extract and display results."""
    # Base directory for origin logs
    base_dir = "../../../eval/log/spider/origin"

    # Extract dev results
    dev_results = extract_all_results(base_dir, 'dev')
    generate_table(dev_results, 'dev')

    # Extract test results
    test_results = extract_all_results(base_dir, 'test')
    generate_table(test_results, 'test')


if __name__ == '__main__':
    main()
