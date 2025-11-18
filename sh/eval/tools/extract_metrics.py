#!/usr/bin/env python3
import os
import re

base_dir = "../../../eval/log/bird/grpo"
episodes = [15, 30, 90]
models = {
    "qwen3b": "qwen_coder_rl_3b",
    "qwen7b": "qwen_coder_rl_7b",
    "qwen3_4b": "qwen3_4b",
    "qwen3_30b": "qwen3_30b"
}

results = {}

for episode in episodes:
    results[episode] = {}
    for model_file, model_name in models.items():
        log_file = f"{base_dir}/step{episode}/bird-{model_file}-all_metrics.log"

        if not os.path.exists(log_file):
            print(f"File not found: {log_file}")
            continue

        with open(log_file, 'r') as f:
            content = f.read()

        # Extract metrics from the final summary section
        metrics = {}

        # Greedy Search (PASS@1)
        match = re.search(r'Greedy Search:\s+([\d.]+)', content)
        if match:
            metrics['pass1'] = float(match.group(1))

        # Major Voting
        match = re.search(r'Major Voting \(k=\s*4\):\s+([\d.]+)', content)
        if match:
            metrics['maj4'] = float(match.group(1))

        match = re.search(r'Major Voting \(k=\s*8\):\s+([\d.]+)', content)
        if match:
            metrics['maj8'] = float(match.group(1))

        match = re.search(r'Major Voting \(k=\s*16\):\s+([\d.]+)', content)
        if match:
            metrics['maj16'] = float(match.group(1))

        # Pass@k
        match = re.search(r'Pass@\s*4:\s+([\d.]+)', content)
        if match:
            metrics['pass4'] = float(match.group(1))

        match = re.search(r'Pass@\s*8:\s+([\d.]+)', content)
        if match:
            metrics['pass8'] = float(match.group(1))

        match = re.search(r'Pass@\s*16:\s+([\d.]+)', content)
        if match:
            metrics['pass16'] = float(match.group(1))

        results[episode][model_name] = metrics

# Print table
print("\n" + "="*100)
print(f"{'Episode':<10} {'Model':<20} {'maj@4':<10} {'maj@8':<10} {'maj@16':<10} {'PASS@1/acc':<12} {'PASS@4':<10} {'PASS@8':<10} {'PASS@16':<10}")
print("="*100)

for episode in episodes:
    for model_name in models.values():
        if model_name in results[episode]:
            m = results[episode][model_name]
            print(f"{episode:<10} {model_name:<20} {m.get('maj4', 0):>6.4f}    {m.get('maj8', 0):>6.4f}    {m.get('maj16', 0):>6.4f}    {m.get('pass1', 0):>6.4f}      {m.get('pass4', 0):>6.4f}    {m.get('pass8', 0):>6.4f}    {m.get('pass16', 0):>6.4f}")
    if episode != episodes[-1]:
        print("-"*100)

print("="*100)
