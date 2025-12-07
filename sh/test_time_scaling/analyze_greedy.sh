#!/bin/bash
# Analyze all T, M, K combinations across all versions and models
# Usage: bash sh/test_time_scaling/analyze_greedy.sh [LIMIT] [DATASET]
# Example: bash sh/test_time_scaling/analyze_greedy.sh 10 bird    # -> limit10
#          bash sh/test_time_scaling/analyze_greedy.sh 0 bird     # -> full

LIMIT="${1:-10}"
DATASET="${2:-bird}"

# Calculate LIMIT_PREFIX based on LIMIT value
if [ "$LIMIT" -gt 0 ] 2>/dev/null; then
    LIMIT_PREFIX="limit${LIMIT}"
else
    LIMIT_PREFIX="full"
fi

BASE_PATH="/mnt/shared-storage-user/zhoujiawei/simple_pj_SQL/SQL-R2"
INFERENCE_DIR="$BASE_PATH/eval_tmp/inference/$LIMIT_PREFIX"

# Output directory based on prefix
OUTPUT_DIR="$BASE_PATH/eval_res/evolve/$LIMIT_PREFIX"
mkdir -p "$OUTPUT_DIR"
OUTPUT_FILE="$OUTPUT_DIR/${DATASET}_analysis_report.txt"

VERSIONS="v1 v2 v3 v3-force v3-overgen v3-force-overgen"
MODELS="qwen3-4b qwen3b qwen7b qwen3-30b"

# Start writing to file (and also print to stdout)
exec > >(tee "$OUTPUT_FILE") 2>&1

echo ""
echo "################################################################################"
echo "#                    Test-Time Scaling Analysis Report                         #"
echo "#                    Dataset: $DATASET | Prefix: $LIMIT_PREFIX                          #"
echo "################################################################################"
echo ""

# =============================================================================
# Table 1: Greedy Results (T=1, M=1, K=4 - single best candidate)
# =============================================================================
echo "================================================================================"
echo " Table 1: Greedy (T=1, M=1, K=4) - Single Best Candidate"
echo "================================================================================"
printf "%-18s" "Version"
for model in $MODELS; do
    printf "%-12s" "$model"
done
echo ""
printf "%-18s" "------------------"
for model in $MODELS; do
    printf "%-12s" "-----------"
done
echo ""

for version in $VERSIONS; do
    printf "%-18s" "$version"
    for model in $MODELS; do
        csv="$INFERENCE_DIR/$version/$model/origin/$DATASET/grid_search_results.csv"
        if [ -f "$csv" ]; then
            val=$(awk -F',' 'NR>1 && $1==1 && $2==1 && $3==4 {print $4}' "$csv" | head -1)
            printf "%-12s" "${val:-N/A}"
        else
            printf "%-12s" "-"
        fi
    done
    echo ""
done
echo ""

# =============================================================================
# Table 2-4: Results by T value (Greedy column from each T)
# =============================================================================
for T in 1 2 3 4; do
    echo "================================================================================"
    echo " Table: T=$T Results (Greedy from each M, K combination)"
    echo "================================================================================"
    echo ""

    for M in 1 2 4; do
        echo "--- M=$M ---"
        printf "%-18s" "Version\\K"
        for K in 4 8 16; do
            printf "%-12s" "K=$K"
        done
        echo ""
        printf "%-18s" "------------------"
        for K in 4 8 16; do
            printf "%-12s" "-----------"
        done
        echo ""

        for version in $VERSIONS; do
            printf "%-18s" "$version"
            for K in 4 8 16; do
                # Collect all model values for this config
                vals=""
                for model in $MODELS; do
                    csv="$INFERENCE_DIR/$version/$model/origin/$DATASET/grid_search_results.csv"
                    if [ -f "$csv" ]; then
                        val=$(awk -F',' -v t="$T" -v m="$M" -v k="$K" 'NR>1 && $1==t && $2==m && $3==k {print $4}' "$csv" | head -1)
                        if [ -n "$val" ] && [ "$val" != "N/A" ]; then
                            vals="$vals $val"
                        fi
                    fi
                done
                # Calculate average if we have values
                if [ -n "$vals" ]; then
                    avg=$(echo $vals | tr ' ' '\n' | awk '{sum+=$1; n++} END {if(n>0) printf "%.2f", sum/n; else print "N/A"}')
                    printf "%-12s" "$avg"
                else
                    printf "%-12s" "-"
                fi
            done
            echo ""
        done
        echo ""
    done
done

# =============================================================================
# Large Table: All Greedy values per (Version, Model) x (T, M, K)
# =============================================================================
echo "================================================================================"
echo " MASTER TABLE: Greedy Values - All Combinations"
echo "================================================================================"
echo ""

for model in $MODELS; do
    echo "=== Model: $model ==="
    printf "%-18s" "Version\\(T,M,K)"
    for T in 1 2 3 4; do
        for M in 1 2 4; do
            printf "%-10s" "($T,$M,4)"
        done
    done
    echo ""

    for version in $VERSIONS; do
        printf "%-18s" "$version"
        for T in 1 2 3 4; do
            for M in 1 2 4; do
                csv="$INFERENCE_DIR/$version/$model/origin/$DATASET/grid_search_results.csv"
                if [ -f "$csv" ]; then
                    val=$(awk -F',' -v t="$T" -v m="$M" 'NR>1 && $1==t && $2==m && $3==4 {print $4}' "$csv" | head -1)
                    printf "%-10s" "${val:-N/A}"
                else
                    printf "%-10s" "-"
                fi
            done
        done
        echo ""
    done
    echo ""
done

# =============================================================================
# Table: pass@K comparison
# =============================================================================
echo "================================================================================"
echo " Pass@K Comparison (T=4, M=4 - best config typically)"
echo "================================================================================"
echo ""

printf "%-18s" "Version\\Model"
for model in $MODELS; do
    printf "%-36s" "$model"
done
echo ""
printf "%-18s" ""
for model in $MODELS; do
    printf "%-12s%-12s%-12s" "pass@4" "pass@8" "pass@16"
done
echo ""
printf "%-18s" "------------------"
for model in $MODELS; do
    printf "%-36s" "-----------------------------------"
done
echo ""

for version in $VERSIONS; do
    printf "%-18s" "$version"
    for model in $MODELS; do
        csv="$INFERENCE_DIR/$version/$model/origin/$DATASET/grid_search_results.csv"
        if [ -f "$csv" ]; then
            row=$(awk -F',' 'NR>1 && $1==4 && $2==4 && $3==16 {print}' "$csv" | head -1)
            if [ -n "$row" ]; then
                p4=$(echo "$row" | cut -d',' -f8)
                p8=$(echo "$row" | cut -d',' -f9)
                p16=$(echo "$row" | cut -d',' -f10)
                printf "%-12s%-12s%-12s" "${p4:-N/A}" "${p8:-N/A}" "${p16:-N/A}"
            else
                printf "%-12s%-12s%-12s" "-" "-" "-"
            fi
        else
            printf "%-12s%-12s%-12s" "-" "-" "-"
        fi
    done
    echo ""
done
echo ""

# =============================================================================
# Table: maj@K comparison
# =============================================================================
echo "================================================================================"
echo " Maj@K Comparison (T=4, M=4)"
echo "================================================================================"
echo ""

printf "%-18s" "Version\\Model"
for model in $MODELS; do
    printf "%-36s" "$model"
done
echo ""
printf "%-18s" ""
for model in $MODELS; do
    printf "%-12s%-12s%-12s" "maj@4" "maj@8" "maj@16"
done
echo ""
printf "%-18s" "------------------"
for model in $MODELS; do
    printf "%-36s" "-----------------------------------"
done
echo ""

for version in $VERSIONS; do
    printf "%-18s" "$version"
    for model in $MODELS; do
        csv="$INFERENCE_DIR/$version/$model/origin/$DATASET/grid_search_results.csv"
        if [ -f "$csv" ]; then
            row=$(awk -F',' 'NR>1 && $1==4 && $2==4 && $3==16 {print}' "$csv" | head -1)
            if [ -n "$row" ]; then
                m4=$(echo "$row" | cut -d',' -f5)
                m8=$(echo "$row" | cut -d',' -f6)
                m16=$(echo "$row" | cut -d',' -f7)
                printf "%-12s%-12s%-12s" "${m4:-N/A}" "${m8:-N/A}" "${m16:-N/A}"
            else
                printf "%-12s%-12s%-12s" "-" "-" "-"
            fi
        else
            printf "%-12s%-12s%-12s" "-" "-" "-"
        fi
    done
    echo ""
done
echo ""

# =============================================================================
# Detailed per-model tables with all metrics
# =============================================================================
echo "================================================================================"
echo " DETAILED TABLES: Per Model, All T/M/K Combinations"
echo "================================================================================"

for model in $MODELS; do
    echo ""
    echo "================================================================================"
    echo " Model: $model"
    echo "================================================================================"

    for version in $VERSIONS; do
        csv="$INFERENCE_DIR/$version/$model/origin/$DATASET/grid_search_results.csv"
        if [ ! -f "$csv" ]; then
            echo "--- $version: NO DATA ---"
            continue
        fi

        echo ""
        echo "--- $version ---"
        printf "%-6s%-6s%-6s%-10s%-10s%-10s%-10s%-10s%-10s%-10s\n" "T" "M" "K" "greedy" "maj@4" "maj@8" "maj@16" "pass@4" "pass@8" "pass@16"
        printf "%-6s%-6s%-6s%-10s%-10s%-10s%-10s%-10s%-10s%-10s\n" "-----" "-----" "-----" "---------" "---------" "---------" "---------" "---------" "---------" "---------"

        # Read and format CSV
        tail -n +2 "$csv" | while IFS=',' read -r t m k greedy maj4 maj8 maj16 pass4 pass8 pass16; do
            printf "%-6s%-6s%-6s%-10s%-10s%-10s%-10s%-10s%-10s%-10s\n" "$t" "$m" "$k" "$greedy" "$maj4" "$maj8" "$maj16" "$pass4" "$pass8" "$pass16"
        done
    done
done

# =============================================================================
# Summary Statistics
# =============================================================================
echo ""
echo "================================================================================"
echo " SUMMARY STATISTICS"
echo "================================================================================"
echo ""

echo "Best Greedy per Version (across all models):"
printf "%-18s%-12s%-20s\n" "Version" "Best" "Model"
printf "%-18s%-12s%-20s\n" "------------------" "-----------" "-------------------"
for version in $VERSIONS; do
    best_val="0"
    best_model=""
    for model in $MODELS; do
        csv="$INFERENCE_DIR/$version/$model/origin/$DATASET/grid_search_results.csv"
        if [ -f "$csv" ]; then
            val=$(awk -F',' 'NR>1 && $1==1 && $2==1 && $3==4 {print $4}' "$csv" | head -1)
            if [ -n "$val" ] && [ "$val" != "N/A" ]; then
                if (( $(echo "$val > $best_val" | bc -l) )); then
                    best_val="$val"
                    best_model="$model"
                fi
            fi
        fi
    done
    printf "%-18s%-12s%-20s\n" "$version" "$best_val" "$best_model"
done

echo ""
echo "Best pass@16 per Version (T=4, M=4, K=16):"
printf "%-18s%-12s%-20s\n" "Version" "Best" "Model"
printf "%-18s%-12s%-20s\n" "------------------" "-----------" "-------------------"
for version in $VERSIONS; do
    best_val="0"
    best_model=""
    for model in $MODELS; do
        csv="$INFERENCE_DIR/$version/$model/origin/$DATASET/grid_search_results.csv"
        if [ -f "$csv" ]; then
            val=$(awk -F',' 'NR>1 && $1==4 && $2==4 && $3==16 {print $10}' "$csv" | head -1)
            if [ -n "$val" ] && [ "$val" != "N/A" ]; then
                if (( $(echo "$val > $best_val" | bc -l) )); then
                    best_val="$val"
                    best_model="$model"
                fi
            fi
        fi
    done
    printf "%-18s%-12s%-20s\n" "$version" "${best_val:-N/A}" "${best_model:-N/A}"
done

echo ""
echo "================================================================================"
echo " Analysis Complete"
echo "================================================================================"
echo ""
echo "Report saved to: $OUTPUT_FILE"
