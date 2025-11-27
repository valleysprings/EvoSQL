#!/usr/bin/env python3
"""
Reward Log Analyzer

分析训练过程中的 reward 日志，帮助诊断问题。

使用方法:
    python analyze_rewards.py logs/reward_details/OmniSQL7B/GRPO/8GPU-OmniSQL7B-GRPO-BASE/
    python analyze_rewards.py logs/reward_details/Qwen2.5-Coder-7B-Instruct/GRPO/8GPU-Qwen2.5-Coder-7B-Instruct-GRPO-BASE/

输出:
    - Reward 统计信息
    - 格式错误的样本
    - 执行错误的样本
    - 成功匹配的样本
"""

import json
import os
import sys
from collections import defaultdict, Counter
from pathlib import Path
import argparse


def load_reward_logs(log_dir):
    """加载所有 reward 日志文件"""
    log_files = list(Path(log_dir).glob("reward_log_*.jsonl"))

    if not log_files:
        print(f"错误: 在 {log_dir} 中没有找到任何 reward 日志文件")
        return []

    print(f"找到 {len(log_files)} 个日志文件")

    all_logs = []
    for log_file in sorted(log_files):
        with open(log_file, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    log_entry = json.loads(line.strip())
                    all_logs.append(log_entry)
                except json.JSONDecodeError:
                    continue

    return all_logs


def analyze_rewards(logs):
    """分析 reward 日志"""

    if not logs:
        print("没有日志数据可供分析")
        return

    print(f"\n{'='*80}")
    print(f" Reward 分析报告 - 共 {len(logs)} 个样本 ".center(80, '='))
    print(f"{'='*80}\n")

    # 统计各种分数
    total_scores = [log['scores']['total_score'] for log in logs]
    format_scores = [log['scores']['format_score'] for log in logs]
    exec_scores = [log['scores']['exec_score'] for log in logs]
    result_scores = [log['scores']['result_score'] for log in logs]

    # 统计格式正确性
    format_correct = sum(1 for log in logs if log['format_correct'])
    format_incorrect = len(logs) - format_correct

    # 统计执行状态
    exec_status_counts = Counter(log.get('exec_status') for log in logs)

    print(f"总体统计:")
    print(f"  - 样本总数: {len(logs)}")
    print(f"  - 平均总分: {sum(total_scores) / len(total_scores):.4f}")
    print(f"  - 总分分布: min={min(total_scores):.2f}, max={max(total_scores):.2f}")
    print()

    print(f"格式验证:")
    print(f"  - 格式正确: {format_correct} ({format_correct/len(logs)*100:.1f}%)")
    print(f"  - 格式错误: {format_incorrect} ({format_incorrect/len(logs)*100:.1f}%)")
    print(f"  - 平均格式分: {sum(format_scores) / len(format_scores):.4f}")
    print()

    print(f"执行状态:")
    for status, count in exec_status_counts.most_common():
        if status is not None:
            print(f"  - {status}: {count} ({count/len(logs)*100:.1f}%)")
    print(f"  - 平均执行分: {sum(exec_scores) / len(exec_scores):.4f}")
    print(f"  - 平均结果分: {sum(result_scores) / len(result_scores):.4f}")
    print()

    # 按总分分组
    score_distribution = defaultdict(int)
    for score in total_scores:
        score_distribution[round(score, 1)] += 1

    print(f"总分分布:")
    for score in sorted(score_distribution.keys()):
        count = score_distribution[score]
        bar = '█' * int(count / len(logs) * 50)
        print(f"  {score:5.1f}: {count:5d} ({count/len(logs)*100:5.1f}%) {bar}")
    print()

    # 展示格式错误的样本
    print(f"\n{'='*80}")
    print(f" 格式错误样本示例 (前5个) ".center(80, '='))
    print(f"{'='*80}\n")

    format_error_samples = [log for log in logs if not log['format_correct']]
    for i, sample in enumerate(format_error_samples[:5]):
        print(f"样本 {sample['sample_id']}:")
        print(f"  - DB: {sample['db_name']}")
        print(f"  - 生成的响应: {sample['generated_response'][:200]}...")
        print(f"  - Think文本: {sample['think_text']}")
        print(f"  - Answer文本: {sample['answer_text']}")
        print(f"  - 预测SQL: {sample['pred_sql']}")
        print(f"  - 分数: {sample['scores']}")
        print()

    # 展示执行错误的样本
    print(f"\n{'='*80}")
    print(f" 执行错误样本示例 (前5个) ".center(80, '='))
    print(f"{'='*80}\n")

    unexecutable_samples = [log for log in logs if log.get('exec_status') == 'Unexecutable']
    for i, sample in enumerate(unexecutable_samples[:5]):
        print(f"样本 {sample['sample_id']}:")
        print(f"  - DB: {sample['db_name']}")
        print(f"  - 金标准SQL: {sample['gold_sql']}")
        print(f"  - 预测SQL: {sample['pred_sql']}")
        print(f"  - 执行状态: {sample['exec_status']}")
        print(f"  - 分数: {sample['scores']}")
        print()

    # 展示成功匹配的样本
    print(f"\n{'='*80}")
    print(f" 成功匹配样本示例 (前5个) ".center(80, '='))
    print(f"{'='*80}\n")

    match_samples = [log for log in logs if log.get('exec_status') == 'Match']
    for i, sample in enumerate(match_samples[:5]):
        print(f"样本 {sample['sample_id']}:")
        print(f"  - DB: {sample['db_name']}")
        print(f"  - 金标准SQL: {sample['gold_sql']}")
        print(f"  - 预测SQL: {sample['pred_sql']}")
        print(f"  - 执行状态: {sample['exec_status']}")
        print(f"  - 分数: {sample['scores']}")
        print()

    print(f"{'='*80}\n")


def main():
    parser = argparse.ArgumentParser(
        description="分析 reward 日志，诊断训练问题"
    )
    parser.add_argument(
        'log_dir',
        type=str,
        help='Reward 日志目录路径'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='输出分析报告到文件 (可选)'
    )

    args = parser.parse_args()

    if not os.path.exists(args.log_dir):
        print(f"错误: 日志目录不存在: {args.log_dir}")
        sys.exit(1)

    logs = load_reward_logs(args.log_dir)

    if args.output:
        # 重定向输出到文件
        original_stdout = sys.stdout
        with open(args.output, 'w', encoding='utf-8') as f:
            sys.stdout = f
            analyze_rewards(logs)
        sys.stdout = original_stdout
        print(f"分析报告已保存到: {args.output}")
    else:
        analyze_rewards(logs)


if __name__ == '__main__':
    main()
