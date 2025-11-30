#!/bin/bash
# Common evaluation script for grid search experiments
#
# Usage:
#   bash sh/test_time_scaling/evaluate_grid_search.sh <BASE_DIR> <EVAL_DIR> <MODEL_TAG> [DATASET]
#
# Example:
#   bash sh/test_time_scaling/evaluate_grid_search.sh \
#       "results/test_time_scaling/grid_search/drgrpo/qwen3b" \
#       "eval_res/spider/evolve/drgrpo" \
#       "qwen3b" \
#       "spider"

# 接收参数
BASE_DIR="${1:?Error: BASE_DIR not provided}"
EVAL_DIR="${2:?Error: EVAL_DIR not provided}"
MODEL_TAG="${3:?Error: MODEL_TAG not provided}"
DATASET="${4:-spider}"  # Default to spider if not provided

echo ""
echo "========================================================================"
echo "Evaluate Grid Search Results"
echo "========================================================================"
echo "BASE_DIR:  $BASE_DIR"
echo "EVAL_DIR:  $EVAL_DIR"
echo "MODEL_TAG: $MODEL_TAG"
echo "DATASET:   $DATASET"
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
#   - V3: current_round_candidates, round_0_candidates (dict with raw_response)
#   - RSA: candidates (string list), candidate_history (list of string lists)
#   - V2: candidates (string list), candidate_history (list of dict lists with sql/raw_response)
#   - Skeleton: candidates (string list), candidate_history (list of dict lists)
results = []
for problem, orig in zip(problems, original):
    final_cands = []

    # Priority 1: V3 fields
    final_cands = problem.get('current_round_candidates', [])
    if not final_cands:
        final_cands = problem.get('round_0_candidates', [])

    # Priority 2: Direct candidates field (RSA, V2, Skeleton)
    if not final_cands:
        final_cands = problem.get('candidates', [])

    # Priority 3: Last round from candidate_history (RSA, V2, Skeleton)
    if not final_cands:
        history = problem.get('candidate_history', [])
        if history:
            final_cands = history[-1]  # Take last round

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

print(f"✓ Extracted {len(results)} results with {len(results[0]['pred_sqls']) if results else 0} candidates each")
PYTHON_SCRIPT

chmod +x /tmp/extract_checkpoint.py

# Extract T=1,2,3,4 from checkpoints for each M
for M in 1 2 4; do
    EXP_DIR="${BASE_DIR}/M${M}_T4_K16"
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
        EXP_DIR="${BASE_DIR}/M${M}_T4_K16"
        PRED_FILE="${EXP_DIR}/${DATASET}_T${T}_results.json"

        if [ ! -f "$PRED_FILE" ]; then
            echo "Warning: $PRED_FILE not found, skipping T=$T, M=$M"
            continue
        fi

        for K in 4 8 16; do
            echo "Evaluating T=$T, M=$M, K=$K..."

            # Evaluation log file in eval_res directory
            EVAL_LOG_FILE="${EVAL_DIR}/${DATASET}-${MODEL_TAG}-T${T}_M${M}_K${K}.log"

            # Use dataset-specific evaluation script
            if [ "$DATASET" = "bird" ]; then
                python src/eval/evaluation_bird_post.py \
                    --pred "$PRED_FILE" \
                    --gold data/BIRD/dev.json \
                    --db_path data/BIRD/database/ \
                    --mode all_metrics \
                    --sampling_num $K \
                    --save_dir sh/eval/bird \
                    > "$EVAL_LOG_FILE" 2>&1
            elif [ "$DATASET" = "spider-test" ]; then
                python src/eval/evaluation_spider_post.py \
                    --pred "$PRED_FILE" \
                    --gold data/Spider/test_gold.sql \
                    --db_path data/Spider/test_database/ \
                    --table data/Spider/test_tables.json \
                    --mode all_metrics \
                    --sampling_num $K \
                    --save_dir sh/eval/spider-test \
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
                    --save_dir sh/eval/spider \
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
# Generate summary table
# ============================================================
echo ""
echo "========================================================================"
echo "GRID SEARCH COMPLETED!"
echo "========================================================================"
echo ""

# Use Python to generate nice table (with proper None handling)
python3 << PYTHON_END
import csv

results_file = "${RESULTS_CSV}"

print("Grid Search Results")
print("=" * 120)
print()
print(f"{'T':<4} {'M':<4} {'K':<6} {'greedy':<8} {'maj@4':<8} {'maj@8':<8} {'maj@16':<9} {'pass@1':<8} {'pass@4':<8} {'pass@8':<8} {'pass@16':<8}")
print("-" * 120)

with open(results_file, 'r') as f:
    reader = csv.DictReader(f)
    for row in reader:
        # Convert all values to strings and handle None/empty
        t = str(row.get('T', '')).strip() or '-'
        m = str(row.get('M', '')).strip() or '-'
        k = str(row.get('K', '')).strip() or '-'

        # Handle metrics - convert N/A and empty to '-'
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

        print(f"{t:<4} {m:<4} {k:<6} {greedy:<8} {maj4:<8} {maj8:<8} {maj16:<9} {pass1:<8} {pass4:<8} {pass8:<8} {pass16:<8}")

print("-" * 120)
print()
print(f"Results saved to: {results_file}")
print("Evaluation logs: ${EVAL_DIR}/${DATASET}-${MODEL_TAG}-*.log")
print("=" * 120)
PYTHON_END

# ============================================================
# Generate analysis summary
# ============================================================
echo ""
echo "Generating analysis summary..."

python3 << PYTHON_ANALYSIS
import csv
import sys

results_file = "${RESULTS_CSV}"
output_file = results_file.replace('.csv', '_analysis.txt')

with open(results_file, 'r') as f:
    reader = csv.DictReader(f)
    rows = list(reader)

# Helper to check if value is valid
def is_valid(val):
    val = str(val).strip() if val else ''
    return val and val != 'N/A' and val != 'None' and val != '-' and val != ''

# Analysis
with open(output_file, 'w') as out:
    out.write("="*80 + "\n")
    out.write("Grid Search Analysis Summary\n")
    out.write("="*80 + "\n\n")

    # Best configurations
    out.write("Top Configurations by Pass@16:\n")
    out.write("-"*80 + "\n")

    valid_rows = [r for r in rows if is_valid(r.get('pass@16', ''))]
    if valid_rows:
        sorted_rows = sorted(valid_rows, key=lambda x: float(x['pass@16']), reverse=True)
        for i, row in enumerate(sorted_rows[:5], 1):
            out.write(f"{i}. T={row['T']}, M={row['M']}, K={row['K']}: pass@16={row['pass@16']}\n")
    else:
        out.write("  No valid pass@16 results found\n")

    out.write("\n")

    # Effect of T (mutations)
    out.write("Effect of T (iterations/mutations):\n")
    out.write("-"*80 + "\n")

    from collections import defaultdict
    t_groups = defaultdict(list)
    for row in rows:
        if is_valid(row.get('pass@8', '')):
            t_groups[row['T']].append(float(row['pass@8']))

    if t_groups:
        for t in sorted(t_groups.keys(), key=int):
            avg = sum(t_groups[t]) / len(t_groups[t])
            out.write(f"  T={t} (mutations={int(t)-1}): avg pass@8 = {avg:.4f} (n={len(t_groups[t])})\n")
    else:
        out.write("  No valid pass@8 results found\n")

    out.write("\n")

    # Effect of M
    out.write("Effect of M (aggregation samples):\n")
    out.write("-"*80 + "\n")

    m_groups = defaultdict(list)
    for row in rows:
        if is_valid(row.get('pass@8', '')):
            m_groups[row['M']].append(float(row['pass@8']))

    if m_groups:
        for m in sorted(m_groups.keys(), key=int):
            avg = sum(m_groups[m]) / len(m_groups[m])
            out.write(f"  M={m}: avg pass@8 = {avg:.4f} (n={len(m_groups[m])})\n")
    else:
        out.write("  No valid results found\n")

    out.write("\n")

    # Effect of K
    out.write("Effect of K (rollouts):\n")
    out.write("-"*80 + "\n")

    k_groups = defaultdict(list)
    for row in rows:
        k = row.get('K', '')
        if not is_valid(k):
            continue
        # Get the appropriate pass@K metric
        pass_key = f"pass@{k}"
        pass_metric = row.get(pass_key, '')
        if is_valid(pass_metric):
            k_groups[k].append(float(pass_metric))

    if k_groups:
        for k in sorted(k_groups.keys(), key=int):
            avg = sum(k_groups[k]) / len(k_groups[k])
            out.write(f"  K={k}: avg pass@{k} = {avg:.4f} (n={len(k_groups[k])})\n")
    else:
        out.write("  No valid results found\n")

    out.write("\n")
    out.write("="*80 + "\n")

print(f"Analysis saved to: {output_file}")

with open(output_file, 'r') as f:
    print(f.read())
PYTHON_ANALYSIS

echo ""
echo "========================================================================"
echo "All results saved to:"
echo "  Results:  ${BASE_DIR}/"
echo "  CSV:      ${RESULTS_CSV}"
echo "  Analysis: ${RESULTS_CSV%.csv}_analysis.txt"
echo ""
echo "Logs saved to:"
echo "  Eval logs:   ${EVAL_DIR}/spider-${MODEL_TAG}-*.log"
echo "========================================================================"
