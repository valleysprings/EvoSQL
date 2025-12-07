#!/bin/bash
# Common evaluation script for grid search experiments
#
# Usage:
#   bash sh/test_time_scaling/evaluate_grid_search.sh <BASE_DIR> <EVAL_DIR> <MODEL_TAG> [DATASET]
#
# Example:
#   bash sh/test_time_scaling/evaluate_grid_search.sh \
#       "eval_tmp/inference/full/v3/qwen3-4b/origin/spider-dev" \
#       "eval_res/evolve/full/v3/spider-dev/origin" \
#       "qwen3-4b" \
#       "spider-dev"

# 接收参数
BASE_DIR="${1:?Error: BASE_DIR not provided}"
EVAL_DIR="${2:?Error: EVAL_DIR not provided}"
MODEL_TAG="${3:?Error: MODEL_TAG not provided}"

# 从 BASE_DIR 解析 VERSION, METHOD_TAG, MODEL_TAG_RAW, DATASET
# BASE_DIR 格式: eval_tmp/inference/(limit${N}|full)/${VERSION}/${MODEL_TAG}/${METHOD_TAG}/${DATASET}
# 需要处理 limit 或 full 前缀（在 inference 后、VERSION 前）
PARSE_DIR="${BASE_DIR#eval_tmp/inference/}"
LIMIT_PREFIX=""
# 如果路径以 limit 或 full 开头，提取前缀
if [[ "$PARSE_DIR" == limit* ]] || [[ "$PARSE_DIR" == full/* ]]; then
    LIMIT_PREFIX="${PARSE_DIR%%/*}/"
    PARSE_DIR="${PARSE_DIR#*/}"
fi

DATASET_FROM_PATH=$(basename "$PARSE_DIR")                                # spider-dev/bird/spider-test
METHOD_TAG=$(basename "$(dirname "$PARSE_DIR")")                          # origin/dapo/grpo/drgrpo
MODEL_TAG_RAW=$(basename "$(dirname "$(dirname "$PARSE_DIR")")")          # qwen3-4b
VERSION=$(basename "$(dirname "$(dirname "$(dirname "$PARSE_DIR")")")")   # v1/v2/v3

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

# Set PYTHONPATH to include the self-evolve module for pickle deserialization
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}/src/self-evolve:${PROJECT_ROOT}/src:${PYTHONPATH:-}"

# Use the extract_checkpoint.py from utils directory
EXTRACT_SCRIPT="${PROJECT_ROOT}/src/utils/extract_checkpoint.py"

# Extract T=1,2,3,4 from checkpoints for each M
for M in 1 2 4; do
    EXP_DIR="${BASE_DIR}/M${M}"
    ORIGINAL="${EXP_DIR}/${DATASET}_self_evolve_results.json"

    echo ""
    echo "Processing M=$M experiments..."

    # T=1 (iter_0.pkl - no mutation, baseline)
    if [ -f "${EXP_DIR}/checkpoints/iter_0.pkl" ]; then
        python "$EXTRACT_SCRIPT" \
            "${EXP_DIR}/checkpoints/iter_0.pkl" \
            "${EXP_DIR}/${DATASET}_T1_results.json" \
            "$ORIGINAL"
        echo "  ✓ T=1 (baseline, no mutation)"
    fi

    # T=2 (iter_1.pkl - 1 mutation)
    if [ -f "${EXP_DIR}/checkpoints/iter_1.pkl" ]; then
        python "$EXTRACT_SCRIPT" \
            "${EXP_DIR}/checkpoints/iter_1.pkl" \
            "${EXP_DIR}/${DATASET}_T2_results.json" \
            "$ORIGINAL"
        echo "  ✓ T=2 (1 mutation)"
    fi

    # T=3 (iter_2.pkl - 2 mutations)
    if [ -f "${EXP_DIR}/checkpoints/iter_2.pkl" ]; then
        python "$EXTRACT_SCRIPT" \
            "${EXP_DIR}/checkpoints/iter_2.pkl" \
            "${EXP_DIR}/${DATASET}_T3_results.json" \
            "$ORIGINAL"
        echo "  ✓ T=3 (2 mutations)"
    fi

    # T=4 (iter_3.pkl or final results - 3 mutations)
    if [ -f "${EXP_DIR}/checkpoints/iter_3.pkl" ]; then
        python "$EXTRACT_SCRIPT" \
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

# CSV header (pass@1 removed as it equals greedy)
echo "T,M,K,greedy,maj@4,maj@8,maj@16,pass@4,pass@8,pass@16" > "$RESULTS_CSV"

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
            SAVE_DIR="eval_tmp/eval_details/${LIMIT_PREFIX}${VERSION}/${MODEL_TAG_RAW}/${METHOD_TAG}/${DATASET}/M${M}"
            mkdir -p "$SAVE_DIR"

            # Evaluation log file in eval_tmp (not eval_res)
            EVAL_LOG_FILE="${SAVE_DIR}/${DATASET}_T${T}_K${K}_eval.log"

            # Use dataset-specific evaluation script
            # All versions (v1/v2/v3) now record exec_info, so use fast eval by default
            if [ -z "$FAST_EVAL" ]; then
                FAST_EVAL=1
            fi

            if [ "$DATASET" = "bird" ]; then
                if [ "$FAST_EVAL" = "1" ]; then
                    python src/eval/evaluation_bird_fast.py \
                        --pred "$PRED_FILE" \
                        --gold data/BIRD/dev.json \
                        --db_path data/BIRD/database/ \
                        --mode all_metrics \
                        --sampling_num $K \
                        --save_dir "$SAVE_DIR" \
                        > "$EVAL_LOG_FILE" 2>&1
                else
                    python src/eval/evaluation_bird_post.py \
                        --pred "$PRED_FILE" \
                        --gold data/BIRD/dev.json \
                        --db_path data/BIRD/database/ \
                        --mode all_metrics \
                        --sampling_num $K \
                        --save_dir "$SAVE_DIR" \
                        > "$EVAL_LOG_FILE" 2>&1
                fi
            elif [ "$DATASET" = "spider-test" ]; then
                if [ "$FAST_EVAL" = "1" ]; then
                    python src/eval/evaluation_spider_fast.py \
                        --pred "$PRED_FILE" \
                        --gold data/Spider/test_gold.sql \
                        --db_path data/Spider/test_database/ \
                        --table data/Spider/test_tables.json \
                        --mode all_metrics \
                        --sampling_num $K \
                        --save_dir "$SAVE_DIR" \
                        > "$EVAL_LOG_FILE" 2>&1
                else
                    python src/eval/evaluation_spider_post.py \
                        --pred "$PRED_FILE" \
                        --gold data/Spider/test_gold.sql \
                        --db_path data/Spider/test_database/ \
                        --table data/Spider/test_tables.json \
                        --mode all_metrics \
                        --sampling_num $K \
                        --save_dir "$SAVE_DIR" \
                        > "$EVAL_LOG_FILE" 2>&1
                fi
            else
                # spider-dev (default)
                if [ "$FAST_EVAL" = "1" ]; then
                    python src/eval/evaluation_spider_fast.py \
                        --pred "$PRED_FILE" \
                        --gold data/Spider/dev_gold.sql \
                        --db_path data/Spider/database/ \
                        --table data/Spider/tables.json \
                        --mode all_metrics \
                        --sampling_num $K \
                        --save_dir "$SAVE_DIR" \
                        > "$EVAL_LOG_FILE" 2>&1
                else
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
            fi

            # Extract metrics from log file
            # The evaluation script only outputs metrics for k <= sampling_num (K)
            # Note: pass@1 == greedy, so we only keep greedy
            GREEDY=$(grep -oP "Greedy Search:\s+\K\d+\.\d+" "$EVAL_LOG_FILE" 2>/dev/null | head -1)

            # maj@4 and pass@4: available when K >= 4
            MAJ4=$(grep -oP "Major Voting \(k= 4\):\s+\K\d+\.\d+" "$EVAL_LOG_FILE" 2>/dev/null | head -1)
            PASS4=$(grep -oP "Pass@ 4 Accuracy:\s+\K\d+\.\d+" "$EVAL_LOG_FILE" 2>/dev/null | head -1)

            # maj@8 and pass@8: only available when K >= 8
            if [ "$K" -ge 8 ]; then
                MAJ8=$(grep -oP "Major Voting \(k= 8\):\s+\K\d+\.\d+" "$EVAL_LOG_FILE" 2>/dev/null | head -1)
                PASS8=$(grep -oP "Pass@ 8 Accuracy:\s+\K\d+\.\d+" "$EVAL_LOG_FILE" 2>/dev/null | head -1)
            else
                MAJ8=""
                PASS8=""
            fi

            # maj@16 and pass@16: only available when K >= 16
            if [ "$K" -ge 16 ]; then
                MAJ16=$(grep -oP "Major Voting \(k=16\):\s+\K\d+\.\d+" "$EVAL_LOG_FILE" 2>/dev/null | head -1)
                PASS16=$(grep -oP "Pass@16 Accuracy:\s+\K\d+\.\d+" "$EVAL_LOG_FILE" 2>/dev/null | head -1)
            else
                MAJ16=""
                PASS16=""
            fi

            # Write to CSV (use N/A for empty values)
            echo "$T,$M,$K,${GREEDY:-N/A},${MAJ4:-N/A},${MAJ8:-N/A},${MAJ16:-N/A},${PASS4:-N/A},${PASS8:-N/A},${PASS16:-N/A}" >> "$RESULTS_CSV"

            echo "  ✓ Done (greedy=${GREEDY:-N/A}, pass@${K}=${PASS4:-${PASS8:-${PASS16:-N/A}}})"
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
lines.append(f"{'T':<4} {'M':<4} {'K':<6} {'greedy':<8} {'maj@4':<8} {'maj@8':<8} {'maj@16':<9} {'pass@4':<8} {'pass@8':<8} {'pass@16':<8}")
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
    pass4 = fmt(row.get('pass@4', ''))
    pass8 = fmt(row.get('pass@8', ''))
    pass16 = fmt(row.get('pass@16', ''))

    lines.append(f"{t:<4} {m:<4} {k:<6} {greedy:<8} {maj4:<8} {maj8:<8} {maj16:<9} {pass4:<8} {pass8:<8} {pass16:<8}")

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

# Top configurations by pass@16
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

# Effect of T (using K=16 rows only for fair comparison)
lines.append("Effect of T (iterations/mutations) at K=16:")
lines.append("-" * 80)

from collections import defaultdict
t_groups = defaultdict(list)
for row in rows:
    if row.get('K', '').strip() == '16' and is_valid(row.get('pass@16', '')):
        t_groups[row['T']].append(float(row['pass@16']))

if t_groups:
    for t in sorted(t_groups.keys(), key=int):
        avg = sum(t_groups[t]) / len(t_groups[t])
        lines.append(f"  T={t} (mutations={int(t)-1}): avg pass@16 = {avg:.4f} (n={len(t_groups[t])})")
else:
    lines.append("  No valid K=16 results found")

lines.append("")

# Effect of M (using K=16 rows only)
lines.append("Effect of M (aggregation samples) at K=16:")
lines.append("-" * 80)

m_groups = defaultdict(list)
for row in rows:
    if row.get('K', '').strip() == '16' and is_valid(row.get('pass@16', '')):
        m_groups[row['M']].append(float(row['pass@16']))

if m_groups:
    for m in sorted(m_groups.keys(), key=int):
        avg = sum(m_groups[m]) / len(m_groups[m])
        lines.append(f"  M={m}: avg pass@16 = {avg:.4f} (n={len(m_groups[m])})")
else:
    lines.append("  No valid results found")

lines.append("")

# Effect of K (compare pass@K at each K level)
lines.append("Effect of K (rollouts) - comparing pass@K at each K:")
lines.append("-" * 80)

# K=4: use pass@4
k4_rows = [r for r in rows if r.get('K', '').strip() == '4' and is_valid(r.get('pass@4', ''))]
if k4_rows:
    avg = sum(float(r['pass@4']) for r in k4_rows) / len(k4_rows)
    lines.append(f"  K=4: avg pass@4 = {avg:.4f} (n={len(k4_rows)})")

# K=8: use pass@8
k8_rows = [r for r in rows if r.get('K', '').strip() == '8' and is_valid(r.get('pass@8', ''))]
if k8_rows:
    avg = sum(float(r['pass@8']) for r in k8_rows) / len(k8_rows)
    lines.append(f"  K=8: avg pass@8 = {avg:.4f} (n={len(k8_rows)})")

# K=16: use pass@16
k16_rows = [r for r in rows if r.get('K', '').strip() == '16' and is_valid(r.get('pass@16', ''))]
if k16_rows:
    avg = sum(float(r['pass@16']) for r in k16_rows) / len(k16_rows)
    lines.append(f"  K=16: avg pass@16 = {avg:.4f} (n={len(k16_rows)})")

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
