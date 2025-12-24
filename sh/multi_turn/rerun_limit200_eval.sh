#!/bin/bash
# Re-run evaluation for multi-turn experiments
# Supports: bird, spider-dev, spider-test
# Supports: v1, v2, v3, v3-force, v3-overgen, v3-force-overgen

cd /mnt/shared-storage-user/zhoujiawei/simple_pj_SQL/SQL-R2

export PYTHONPATH="$PWD/src:$PWD/src/self_evolve:$PYTHONPATH"

# Configuration - modify these as needed
VERSIONS="${VERSIONS:-v1 v2 v3 v3-force v3-overgen v3-force-overgen}"
METHOD="origin"
MODELS="${MODELS:-qwen3b qwen7b qwen3-4b qwen3-30b}"
DATASETS="${DATASETS:-bird}"

echo "Re-evaluating multi-turn experiments"
echo "Versions: $VERSIONS"
echo "Datasets: $DATASETS"
echo "Models: $MODELS"
echo "============================================================"

for VERSION in $VERSIONS; do
  for DATASET in $DATASETS; do
    for MODEL in $MODELS; do
        BASE_DIR="eval_tmp/inference/limit200/${VERSION}/${MODEL}/${METHOD}/${DATASET}"

        if [ ! -d "$BASE_DIR" ]; then
            echo "Skip: $BASE_DIR not found"
            continue
        fi

        EVAL_DIR="eval_res/evolve/limit200/${VERSION}/${DATASET}/${METHOD}"
        LOG_DIR="logs/multi_turn/limit200/${VERSION}/${DATASET}/${METHOD}"
        LOG_FILE="${LOG_DIR}/${MODEL}.log"

        mkdir -p "$EVAL_DIR" "$LOG_DIR"

        echo ""
        echo "========================================================================"
        echo "Re-evaluating: $VERSION / $MODEL / $METHOD / $DATASET"
        echo "========================================================================"

        # Create CSV header
        RESULTS_CSV="${BASE_DIR}/grid_search_results.csv"
        echo "T,M,K,greedy,maj@4,maj@8,maj@16,pass@4,pass@8,pass@16" > "$RESULTS_CSV"

        for M in 1 2 4; do
            for T in 1 2 3 4; do
                PRED_FILE="${BASE_DIR}/M${M}/${DATASET}_T${T}_results.json"

                if [ ! -f "$PRED_FILE" ]; then
                    echo "Warning: $PRED_FILE not found, skipping T=$T, M=$M"
                    for K in 4 8 16; do
                        echo "$T,$M,$K,N/A,N/A,N/A,N/A,N/A,N/A,N/A" >> "$RESULTS_CSV"
                    done
                    continue
                fi

                for K in 4 8 16; do
                    echo "Evaluating T=$T, M=$M, K=$K..."

                    SAVE_DIR="eval_tmp/eval_details/limit200/${VERSION}/${MODEL}/${METHOD}/${DATASET}/M${M}"
                    mkdir -p "$SAVE_DIR"
                    EVAL_LOG_FILE="${SAVE_DIR}/${DATASET}_T${T}_K${K}_eval.log"

                    # Evaluate based on dataset type
                    if [ "$DATASET" = "bird" ]; then
                        python src/single_turn/evaluation_bird.py \
                            --pred "$PRED_FILE" \
                            --gold data/BIRD/dev.json \
                            --db_path data/BIRD/database/ \
                            --mode all_metrics \
                            --sampling_num $K \
                            --save_dir "$SAVE_DIR" \
                            > "$EVAL_LOG_FILE" 2>&1
                    elif [ "$DATASET" = "spider-test" ]; then
                        python src/single_turn/evaluation_spider.py \
                            --pred "$PRED_FILE" \
                            --gold data/Spider/test_gold.sql \
                            --db_path data/Spider/test_database/ \
                            --table data/Spider/test_tables.json \
                            --mode all_metrics \
                            --sampling_num $K \
                            --save_dir "$SAVE_DIR" \
                            > "$EVAL_LOG_FILE" 2>&1
                    else
                        # spider-dev
                        python src/single_turn/evaluation_spider.py \
                            --pred "$PRED_FILE" \
                            --gold data/Spider/dev_gold.sql \
                            --db_path data/Spider/database/ \
                            --table data/Spider/tables.json \
                            --mode all_metrics \
                            --sampling_num $K \
                            --save_dir "$SAVE_DIR" \
                            > "$EVAL_LOG_FILE" 2>&1
                    fi

                    # Extract metrics
                    GREEDY=$(grep -oP "Greedy Search Accuracy:\s+\K\d+\.\d+" "$EVAL_LOG_FILE" 2>/dev/null | head -1)
                    MAJ4=$(grep -oP "Major Voting \(k= ?4\) Accuracy:\s+\K\d+\.\d+" "$EVAL_LOG_FILE" 2>/dev/null | head -1)
                    PASS4=$(grep -oP "Pass@ ?4 Accuracy:\s+\K\d+\.\d+" "$EVAL_LOG_FILE" 2>/dev/null | head -1)

                    if [ "$K" -ge 8 ]; then
                        MAJ8=$(grep -oP "Major Voting \(k= ?8\) Accuracy:\s+\K\d+\.\d+" "$EVAL_LOG_FILE" 2>/dev/null | head -1)
                        PASS8=$(grep -oP "Pass@ ?8 Accuracy:\s+\K\d+\.\d+" "$EVAL_LOG_FILE" 2>/dev/null | head -1)
                    else
                        MAJ8=""
                        PASS8=""
                    fi

                    if [ "$K" -ge 16 ]; then
                        MAJ16=$(grep -oP "Major Voting \(k= ?16\) Accuracy:\s+\K\d+\.\d+" "$EVAL_LOG_FILE" 2>/dev/null | head -1)
                        PASS16=$(grep -oP "Pass@ ?16 Accuracy:\s+\K\d+\.\d+" "$EVAL_LOG_FILE" 2>/dev/null | head -1)
                    else
                        MAJ16=""
                        PASS16=""
                    fi

                    echo "$T,$M,$K,${GREEDY:-N/A},${MAJ4:-N/A},${MAJ8:-N/A},${MAJ16:-N/A},${PASS4:-N/A},${PASS8:-N/A},${PASS16:-N/A}" >> "$RESULTS_CSV"
                    echo "  Done (greedy=${GREEDY:-N/A}, pass@${K}=${PASS4:-${PASS8:-${PASS16:-N/A}}})"
                done
            done
        done

        # Generate summary and append to log
        echo "" >> "$LOG_FILE"
        echo "========================================================================" >> "$LOG_FILE"
        echo "RE-EVALUATION RESULTS ($(date))" >> "$LOG_FILE"
        echo "========================================================================" >> "$LOG_FILE"

        python3 << PYTHON_END >> "$LOG_FILE"
import csv

results_file = "${RESULTS_CSV}"

print("\nGrid Search Results")
print("=" * 120)
print(f"{'T':<4} {'M':<4} {'K':<6} {'greedy':<8} {'maj@4':<8} {'maj@8':<8} {'maj@16':<9} {'pass@4':<8} {'pass@8':<8} {'pass@16':<8}")
print("-" * 120)

with open(results_file, 'r') as f:
    reader = csv.DictReader(f)
    for row in reader:
        def fmt(v):
            if v == 'N/A' or not v:
                return '-'
            try:
                return f"{float(v):.4f}"
            except:
                return v
        print(f"{row['T']:<4} {row['M']:<4} {row['K']:<6} {fmt(row['greedy']):<8} {fmt(row['maj@4']):<8} {fmt(row['maj@8']):<8} {fmt(row['maj@16']):<9} {fmt(row['pass@4']):<8} {fmt(row['pass@8']):<8} {fmt(row['pass@16']):<8}")

print("-" * 120)
PYTHON_END

        echo "  Summary appended to: $LOG_FILE"
    done
  done
done

echo ""
echo "============================================================"
echo "All evaluations completed!"
echo "============================================================"
