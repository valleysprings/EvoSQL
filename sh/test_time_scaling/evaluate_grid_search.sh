#!/bin/bash
# Common evaluation script for grid search experiments
#
# Usage:
#   bash sh/test_time_scaling/evaluate_grid_search.sh <BASE_DIR> <EVAL_DIR> <MODEL_TAG> [DATASET]
#
# Example:
#   bash sh/test_time_scaling/evaluate_grid_search.sh \
#       "eval_tmp/inference/v3/qwen3-4b/origin/spider-dev" \
#       "eval_res/spider-dev/evolve/v3/origin" \
#       "qwen3-4b" \
#       "spider-dev"

# 接收参数
BASE_DIR="${1:?Error: BASE_DIR not provided}"
EVAL_DIR="${2:?Error: EVAL_DIR not provided}"
MODEL_TAG="${3:?Error: MODEL_TAG not provided}"

# 从 BASE_DIR 解析 VERSION, METHOD_TAG, MODEL_TAG_RAW, DATASET
# BASE_DIR 格式: eval_tmp/inference/${VERSION}/${MODEL_TAG}/${METHOD_TAG}/${DATASET}
DATASET_FROM_PATH=$(basename "$BASE_DIR")                                # spider-dev/bird/spider-test
METHOD_TAG=$(basename "$(dirname "$BASE_DIR")")                          # origin/dapo/grpo/drgrpo
MODEL_TAG_RAW=$(basename "$(dirname "$(dirname "$BASE_DIR")")")          # qwen3-4b
VERSION=$(basename "$(dirname "$(dirname "$(dirname "$BASE_DIR")")")")   # v1/v2/v3

# 如果用户提供了DATASET参数，使用它；否则使用从路径解析的
DATASET="${4:-$DATASET_FROM_PATH}"

echo ""
echo "========================================================================"
echo "Evaluate Grid Search Results"
echo "========================================================================"
echo "BASE_DIR:  $BASE_DIR"
echo "EVAL_DIR:  $EVAL_DIR"
echo "MODEL_TAG: $MODEL_TAG"
echo "DATASET:   $DATASET"
echo "VERSION:   $VERSION"
echo "METHOD:    $METHOD_TAG"
echo "MODEL:     $MODEL_TAG_RAW"
echo "========================================================================"

# ============================================================
# Phase 2: Extract ALL iterations (T=1,2,3,4) from checkpoints
# ============================================================
echo ""
echo "PHASE 2: Extracting all iterations from checkpoints..."
echo "──────────────────────────────────────────────────────────────────────"

# Create extraction script
cat > /tmp/extract_checkpoint.py << 'PYTHON_SCRIPT'
#!/usr/bin/env python3
import pickle
import json
import re
import sys

def extract_sql(text):
    if not text:
        return ""

    # Try SQL code block (```sql ... ```)
    pattern = r'```sql\s*(.*?)\s*```'
    matches = list(re.finditer(pattern, text, re.DOTALL | re.IGNORECASE))
    if matches:
        return matches[-1].group(1).strip()

    # Try generic code block with SELECT (``` SELECT ... ```)
    pattern = r'```\s*(SELECT\s+.*?)\s*```'
    matches = list(re.finditer(pattern, text, re.DOTALL | re.IGNORECASE))
    if matches:
        return matches[-1].group(1).strip()

    # Try answer tags
    answer_pattern = r'<answer>(.*?)</answer>'
    answer_matches = list(re.finditer(answer_pattern, text, re.DOTALL | re.IGNORECASE))
    if answer_matches:
        answer_text = answer_matches[-1].group(1).strip()
        # Check for SQL inside answer
        sql_pattern = r'```sql\s*(.*?)\s*```'
        sql_matches = list(re.finditer(sql_pattern, answer_text, re.DOTALL | re.IGNORECASE))
        if sql_matches:
            return sql_matches[-1].group(1).strip()
        # Check if answer contains SELECT...FROM
        if re.search(r'\bSELECT\b.*\bFROM\b', answer_text, re.IGNORECASE | re.DOTALL):
            return answer_text

    # Fallback: try to find SELECT statement with FROM clause
    # Requires SELECT ... FROM to avoid matching natural language
    pattern = r'(SELECT\s+.+?\s+FROM\s+.+?)(?:;|$)'
    matches = list(re.finditer(pattern, text, re.DOTALL | re.IGNORECASE))
    if matches:
        sql = matches[-1].group(1).strip()
        # Reject if it looks like natural language (numbered steps, bullets)
        if not re.search(r'^\d+\.\s', sql, re.MULTILINE) and not re.search(r'^-\s', sql, re.MULTILINE):
            return sql

    # Return empty string if no valid SQL found
    return ""

if len(sys.argv) < 4:
    print("Usage: python extract_checkpoint.py <checkpoint.pkl> <output.json> <original.json>")
    sys.exit(1)

checkpoint_file = sys.argv[1]
output_file = sys.argv[2]
original_file = sys.argv[3]

# Load checkpoint
print(f"Loading checkpoint: {checkpoint_file}")
with open(checkpoint_file, 'rb') as f:
    problems = pickle.load(f)

# Load original for metadata
with open(original_file, 'r') as f:
    original = json.load(f)

# Extract candidates - support all methods: RSA, V2, V3, Skeleton
# Each method stores candidates differently:
#   - V3: top_k_candidates (sorted by confidence, MUST exist and have exactly K candidates)
#   - RSA: candidates (string list), candidate_history (list of string lists)
#   - V2: candidates (string list), candidate_history (list of dict lists with sql/raw_response)

TARGET_K = 16  # Expected number of candidates per problem

results = []
for prob_idx, (problem, orig) in enumerate(zip(problems, original)):
    final_cands = []

    # Priority 1: top_k_candidates (V3 Skeleton)
    if problem.get('top_k_candidates'):
        final_cands = problem.get('top_k_candidates', [])

    # Priority 2: Direct candidates field (RSA, V2)
    if not final_cands:
        final_cands = problem.get('candidates', [])

    # Priority 3: Merge ALL candidate_history and sort by confidence (fallback)
    if not final_cands:
        history = problem.get('candidate_history', [])
        if history:
            all_candidates = []
            for round_cands in history:
                all_candidates.extend(round_cands)

            # Sort by confidence if available, then by exec success
            if all_candidates and isinstance(all_candidates[0], dict):
                all_candidates.sort(
                    key=lambda x: (
                        x.get('confidence', 0),
                        1 if x.get('exec_info', {}).get('has_result') else 0,
                        1 if x.get('exec_info', {}).get('syntax_valid') else 0
                    ),
                    reverse=True
                )
            final_cands = all_candidates[:TARGET_K]

    # Pad with duplicates if we have fewer than TARGET_K candidates
    # Note: Do NOT pad - evaluation will use all available candidates
    # pass@K will be computed using the available rollouts only
    assert final_cands, f"Problem {prob_idx}: no candidates found - this should not happen!"

    # Extract SQL from candidates
    extracted = []
    for cand in final_cands:
        if isinstance(cand, dict):
            # V2/V3/Skeleton dict format
            text = cand.get('raw_response', cand.get('sql', ''))
        else:
            # RSA string format
            text = str(cand)
        extracted.append(extract_sql(text))

    results.append({
        'db_id': orig['db_id'],
        'question': orig['question'],
        'query': extracted[0] if extracted else "",
        'pred_sqls': extracted,
        'gold_sql': orig.get('gold_sql', '')
    })

# Save
with open(output_file, 'w', encoding='utf-8') as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

# Print summary with min/max candidates
if results:
    n_cands = [len(r['pred_sqls']) for r in results]
    print(f"✓ Extracted {len(results)} results (candidates per problem: min={min(n_cands)}, max={max(n_cands)})")
PYTHON_SCRIPT

chmod +x /tmp/extract_checkpoint.py

# Set PYTHONPATH to include the self-evolve module for pickle deserialization
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}/src/self-evolve:${PROJECT_ROOT}/src:${PYTHONPATH:-}"

# Extract T=1,2,3,4 from checkpoints for each M
for M in 1 2 4; do
    EXP_DIR="${BASE_DIR}/M${M}"
    ORIGINAL="${EXP_DIR}/${DATASET}_self_evolve_results.json"

    echo ""
    echo "Processing M=$M experiments..."

    # T=1 (iter_0.pkl - no mutation, baseline)
    if [ -f "${EXP_DIR}/checkpoints/iter_0.pkl" ]; then
        python /tmp/extract_checkpoint.py \
            "${EXP_DIR}/checkpoints/iter_0.pkl" \
            "${EXP_DIR}/${DATASET}_T1_results.json" \
            "$ORIGINAL"
        echo "  ✓ T=1 (baseline, no mutation)"
    fi

    # T=2 (iter_1.pkl - 1 mutation)
    if [ -f "${EXP_DIR}/checkpoints/iter_1.pkl" ]; then
        python /tmp/extract_checkpoint.py \
            "${EXP_DIR}/checkpoints/iter_1.pkl" \
            "${EXP_DIR}/${DATASET}_T2_results.json" \
            "$ORIGINAL"
        echo "  ✓ T=2 (1 mutation)"
    fi

    # T=3 (iter_2.pkl - 2 mutations)
    if [ -f "${EXP_DIR}/checkpoints/iter_2.pkl" ]; then
        python /tmp/extract_checkpoint.py \
            "${EXP_DIR}/checkpoints/iter_2.pkl" \
            "${EXP_DIR}/${DATASET}_T3_results.json" \
            "$ORIGINAL"
        echo "  ✓ T=3 (2 mutations)"
    fi

    # T=4 (iter_3.pkl or final results - 3 mutations)
    if [ -f "${EXP_DIR}/checkpoints/iter_3.pkl" ]; then
        python /tmp/extract_checkpoint.py \
            "${EXP_DIR}/checkpoints/iter_3.pkl" \
            "${EXP_DIR}/${DATASET}_T4_results.json" \
            "$ORIGINAL"
        echo "  ✓ T=4 (3 mutations)"
    elif [ -f "$ORIGINAL" ]; then
        cp "$ORIGINAL" "${EXP_DIR}/${DATASET}_T4_results.json"
        echo "  ✓ T=4 (copied from final results)"
    fi
done

echo ""
echo "✓ Phase 2 completed: All results extracted"

# ============================================================
# Phase 3: Evaluate all configurations
# ============================================================
echo ""
echo "PHASE 3: Evaluating all configurations..."
echo "──────────────────────────────────────────────────────────────────────"

mkdir -p "$EVAL_DIR"
RESULTS_CSV="${BASE_DIR}/grid_search_results.csv"

# CSV header
echo "T,M,K,greedy,maj@4,maj@8,maj@16,pass@1,pass@4,pass@8,pass@16" > "$RESULTS_CSV"

for M in 1 2 4; do
    for T in 1 2 3 4; do
        EXP_DIR="${BASE_DIR}/M${M}"
        PRED_FILE="${EXP_DIR}/${DATASET}_T${T}_results.json"

        if [ ! -f "$PRED_FILE" ]; then
            echo "Warning: $PRED_FILE not found, skipping T=$T, M=$M"
            continue
        fi

        for K in 4 8 16; do
            echo "Evaluating T=$T, M=$M, K=$K..."

            # Save dir for eval details
            SAVE_DIR="eval_tmp/eval_details/${VERSION}/${MODEL_TAG_RAW}/${METHOD_TAG}/${DATASET}/M${M}"
            mkdir -p "$SAVE_DIR"

            # Evaluation log file in eval_tmp (not eval_res)
            EVAL_LOG_FILE="${SAVE_DIR}/${DATASET}_T${T}_K${K}_eval.log"

            # Use dataset-specific evaluation script
            if [ "$DATASET" = "bird" ]; then
                python src/eval/evaluation_bird_post.py \
                    --pred "$PRED_FILE" \
                    --gold data/BIRD/dev.json \
                    --db_path data/BIRD/database/ \
                    --mode all_metrics \
                    --sampling_num $K \
                    --save_dir "$SAVE_DIR" \
                    > "$EVAL_LOG_FILE" 2>&1
            elif [ "$DATASET" = "spider-test" ]; then
                python src/eval/evaluation_spider_post.py \
                    --pred "$PRED_FILE" \
                    --gold data/Spider/test_gold.sql \
                    --db_path data/Spider/test_database/ \
                    --table data/Spider/test_tables.json \
                    --mode all_metrics \
                    --sampling_num $K \
                    --save_dir "$SAVE_DIR" \
                    > "$EVAL_LOG_FILE" 2>&1
            else
                # spider-dev (default)
                python src/eval/evaluation_spider_post.py \
                    --pred "$PRED_FILE" \
                    --gold data/Spider/dev_gold.sql \
                    --db_path data/Spider/database/ \
                    --table data/Spider/tables.json \
                    --mode all_metrics \
                    --sampling_num $K \
                    --save_dir "$SAVE_DIR" \
                    > "$EVAL_LOG_FILE" 2>&1
            fi

            # Extract metrics (handle empty/missing values, take first match only)
            GREEDY=$(grep -oP "Greedy Search:\s+\K\d+\.\d+" "$EVAL_LOG_FILE" 2>/dev/null | head -1)
            MAJ4=$(grep -oP "Major Voting \(k= 4\):\s+\K\d+\.\d+" "$EVAL_LOG_FILE" 2>/dev/null | head -1)
            MAJ8=$(grep -oP "Major Voting \(k= 8\):\s+\K\d+\.\d+" "$EVAL_LOG_FILE" 2>/dev/null | head -1)
            MAJ16=$(grep -oP "Major Voting \(k=16\):\s+\K\d+\.\d+" "$EVAL_LOG_FILE" 2>/dev/null | head -1)
            PASS1=$(grep -oP "Pass@ 1 Accuracy:\s+\K\d+\.\d+" "$EVAL_LOG_FILE" 2>/dev/null | head -1)
            PASS4=$(grep -oP "Pass@ 4 Accuracy:\s+\K\d+\.\d+" "$EVAL_LOG_FILE" 2>/dev/null | head -1)
            PASS8=$(grep -oP "Pass@ 8 Accuracy:\s+\K\d+\.\d+" "$EVAL_LOG_FILE" 2>/dev/null | head -1)
            PASS16=$(grep -oP "Pass@16 Accuracy:\s+\K\d+\.\d+" "$EVAL_LOG_FILE" 2>/dev/null | head -1)

            # Write to CSV (use N/A for empty values)
            echo "$T,$M,$K,${GREEDY:-N/A},${MAJ4:-N/A},${MAJ8:-N/A},${MAJ16:-N/A},${PASS1:-N/A},${PASS4:-N/A},${PASS8:-N/A},${PASS16:-N/A}" >> "$RESULTS_CSV"

            echo "  ✓ Done (pass@1=${PASS1:-N/A})"
        done
    done
done

echo ""
echo "✓ Phase 3 completed: All evaluations done"

# ============================================================
# Generate summary table and save to eval_res
# ============================================================
echo ""
echo "========================================================================"
echo "GRID SEARCH COMPLETED!"
echo "========================================================================"
echo ""

# Summary file in eval_res
SUMMARY_FILE="${EVAL_DIR}/${MODEL_TAG_RAW}_summary.log"
mkdir -p "$(dirname "$SUMMARY_FILE")"

# Use Python to generate nice table and save to summary file
python3 << PYTHON_END
import csv
import sys

results_file = "${RESULTS_CSV}"
summary_file = "${SUMMARY_FILE}"

lines = []

lines.append("Grid Search Results")
lines.append("=" * 120)
lines.append("")
lines.append(f"{'T':<4} {'M':<4} {'K':<6} {'greedy':<8} {'maj@4':<8} {'maj@8':<8} {'maj@16':<9} {'pass@1':<8} {'pass@4':<8} {'pass@8':<8} {'pass@16':<8}")
lines.append("-" * 120)

with open(results_file, 'r') as f:
    reader = csv.DictReader(f)
    rows = list(reader)

for row in rows:
    t = str(row.get('T', '')).strip() or '-'
    m = str(row.get('M', '')).strip() or '-'
    k = str(row.get('K', '')).strip() or '-'

    def fmt(val):
        val = str(val).strip() if val else ''
        return '-' if (not val or val == 'N/A' or val == 'None') else val

    greedy = fmt(row.get('greedy', ''))
    maj4 = fmt(row.get('maj@4', ''))
    maj8 = fmt(row.get('maj@8', ''))
    maj16 = fmt(row.get('maj@16', ''))
    pass1 = fmt(row.get('pass@1', ''))
    pass4 = fmt(row.get('pass@4', ''))
    pass8 = fmt(row.get('pass@8', ''))
    pass16 = fmt(row.get('pass@16', ''))

    lines.append(f"{t:<4} {m:<4} {k:<6} {greedy:<8} {maj4:<8} {maj8:<8} {maj16:<9} {pass1:<8} {pass4:<8} {pass8:<8} {pass16:<8}")

lines.append("-" * 120)
lines.append("")

# Analysis section
lines.append("=" * 80)
lines.append("Grid Search Analysis Summary")
lines.append("=" * 80)
lines.append("")

def is_valid(val):
    val = str(val).strip() if val else ''
    return val and val != 'N/A' and val != 'None' and val != '-' and val != ''

# Top configurations
lines.append("Top Configurations by Pass@16:")
lines.append("-" * 80)

valid_rows = [r for r in rows if is_valid(r.get('pass@16', ''))]
if valid_rows:
    sorted_rows = sorted(valid_rows, key=lambda x: float(x['pass@16']), reverse=True)
    for i, row in enumerate(sorted_rows[:5], 1):
        lines.append(f"{i}. T={row['T']}, M={row['M']}, K={row['K']}: pass@16={row['pass@16']}")
else:
    lines.append("  No valid pass@16 results found")

lines.append("")

# Effect of T
lines.append("Effect of T (iterations/mutations):")
lines.append("-" * 80)

from collections import defaultdict
t_groups = defaultdict(list)
for row in rows:
    if is_valid(row.get('pass@8', '')):
        t_groups[row['T']].append(float(row['pass@8']))

if t_groups:
    for t in sorted(t_groups.keys(), key=int):
        avg = sum(t_groups[t]) / len(t_groups[t])
        lines.append(f"  T={t} (mutations={int(t)-1}): avg pass@8 = {avg:.4f} (n={len(t_groups[t])})")
else:
    lines.append("  No valid pass@8 results found")

lines.append("")

# Effect of M
lines.append("Effect of M (aggregation samples):")
lines.append("-" * 80)

m_groups = defaultdict(list)
for row in rows:
    if is_valid(row.get('pass@8', '')):
        m_groups[row['M']].append(float(row['pass@8']))

if m_groups:
    for m in sorted(m_groups.keys(), key=int):
        avg = sum(m_groups[m]) / len(m_groups[m])
        lines.append(f"  M={m}: avg pass@8 = {avg:.4f} (n={len(m_groups[m])})")
else:
    lines.append("  No valid results found")

lines.append("")

# Effect of K
lines.append("Effect of K (rollouts):")
lines.append("-" * 80)

k_groups = defaultdict(list)
for row in rows:
    k = row.get('K', '')
    if not is_valid(k):
        continue
    pass_key = f"pass@{k}"
    pass_metric = row.get(pass_key, '')
    if is_valid(pass_metric):
        k_groups[k].append(float(pass_metric))

if k_groups:
    for k in sorted(k_groups.keys(), key=int):
        avg = sum(k_groups[k]) / len(k_groups[k])
        lines.append(f"  K={k}: avg pass@{k} = {avg:.4f} (n={len(k_groups[k])})")
else:
    lines.append("  No valid results found")

lines.append("")
lines.append("=" * 80)

# Print to stdout
output = "\n".join(lines)
print(output)

# Save to summary file
with open(summary_file, 'w') as f:
    f.write(output)
    f.write("\n")

print(f"\nSummary saved to: {summary_file}")
PYTHON_END

echo ""
echo "========================================================================"
echo "All results saved to:"
echo "  Summary:  ${SUMMARY_FILE}"
echo "  CSV:      ${RESULTS_CSV}"
echo "========================================================================"
