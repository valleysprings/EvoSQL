#!/bin/bash

# Merge step_15, step_30, and step_90 checkpoints for all models
# This merges the key checkpoints you mentioned for inference

echo "============================================"
echo "Merging step_15, step_30, and step_90 checkpoints"
echo "============================================"
echo ""

# Define checkpoints to merge (step 15, 30, and 90)
CHECKPOINTS=(
    # DAPO Qwen2.5 Coder 3B
    "checkpoints/8GPU-Qwen2.5-Coder-3B-Instruct-DAPO-BASE/global_step_15"
    "checkpoints/8GPU-Qwen2.5-Coder-3B-Instruct-DAPO-BASE/global_step_30"

    # DAPO Qwen2.5 Coder 7B
    "checkpoints/8GPU-Qwen2.5-Coder-7B-Instruct-DAPO-BASE/global_step_15"
    "checkpoints/8GPU-Qwen2.5-Coder-7B-Instruct-DAPO-BASE/global_step_30"

    # DAPO Qwen3 4B
    "checkpoints/8GPU-qwen3-4b-DAPO-BASE/global_step_15"
    "checkpoints/8GPU-qwen3-4b-DAPO-BASE/global_step_30"

    # DAPO Qwen3 30B
    "checkpoints/8GPU-qwen3-30b-DAPO-BASE/global_step_15"
    "checkpoints/8GPU-qwen3-30b-DAPO-BASE/global_step_30"

    # DRGRPO 3B
    # "checkpoints/8GPU-Qwen2.5-Coder-3B-Instruct-DRGRPO-BASE/global_step_15"
    # "checkpoints/8GPU-Qwen2.5-Coder-3B-Instruct-DRGRPO-BASE/global_step_30"
    # "checkpoints/8GPU-Qwen2.5-Coder-3B-Instruct-DRGRPO-BASE/global_step_90"

    # GRPO 3B
    # "checkpoints/8GPU-Qwen2.5-Coder-3B-Instruct-GRPO-BASE/global_step_15"
    # "checkpoints/8GPU-Qwen2.5-Coder-3B-Instruct-GRPO-BASE/global_step_30"
    # "checkpoints/8GPU-Qwen2.5-Coder-3B-Instruct-GRPO-BASE/global_step_90"

    # DRGRPO 7B
    # "checkpoints/8GPU-Qwen2.5-Coder-7B-Instruct-DRGRPO-BASE/global_step_15"
    # "checkpoints/8GPU-Qwen2.5-Coder-7B-Instruct-DRGRPO-BASE/global_step_30"
    # "checkpoints/8GPU-Qwen2.5-Coder-7B-Instruct-DRGRPO-BASE/global_step_90"

    # GRPO 7B
    # "checkpoints/8GPU-Qwen2.5-Coder-7B-Instruct-GRPO-BASE/global_step_15"
    # "checkpoints/8GPU-Qwen2.5-Coder-7B-Instruct-GRPO-BASE/global_step_30"
    # "checkpoints/8GPU-Qwen2.5-Coder-7B-Instruct-GRPO-BASE/global_step_90"

    # DRGRPO Qwen3 4B
    # "checkpoints/8GPU-qwen3-4b-DRGRPO-BASE/global_step_15"
    # "checkpoints/8GPU-qwen3-4b-DRGRPO-BASE/global_step_30"

    # GRPO Qwen3 4B
    # "checkpoints/8GPU-qwen3-4b-GRPO-BASE/global_step_15"
    # "checkpoints/8GPU-qwen3-4b-GRPO-BASE/global_step_30"

    # DRGRPO Qwen3 30B
    # "checkpoints/8GPU-qwen3_30b-DRGRPO-BASE/global_step_15"
    # "checkpoints/8GPU-qwen3_30b-DRGRPO-BASE/global_step_30"

    # GRPO Qwen3 30B
    # "checkpoints/8GPU-qwen3_30b-GRPO-BASE/global_step_15"
    # "checkpoints/8GPU-qwen3_30b-GRPO-BASE/global_step_30"
)

# Function to merge a single checkpoint
# Returns: 0=newly merged, 1=skipped (already exists), 2=error
merge_checkpoint() {
    local checkpoint_path=$1
    local actor_dir="${checkpoint_path}/actor"
    local target_dir="${checkpoint_path}_merged"

    echo "============================================"
    echo "Merging: $(basename $(dirname $checkpoint_path))/$(basename $checkpoint_path)"
    echo "============================================"

    # Check if checkpoint directory exists
    if [ ! -d "$checkpoint_path" ]; then
        echo "⚠ WARNING: Checkpoint not found: $checkpoint_path"
        echo ""
        return 2
    fi

    # Check if actor directory exists
    if [ ! -d "$actor_dir" ]; then
        echo "⚠ WARNING: Actor directory not found: $actor_dir"
        echo "⏭ Skipping..."
        echo ""
        return 2
    fi

    # Check if already merged
    if [ -d "$target_dir" ]; then
        echo "✓ Already merged: $target_dir"
        echo "⏭ Skipping..."
        echo ""
        return 1
    fi

    # Create target directory
    mkdir -p "$target_dir"

    # Run the merge
    echo "⏳ Starting merge..."

    if python -m verl.model_merger merge \
        --backend fsdp \
        --local_dir "$actor_dir" \
        --target_dir "$target_dir"; then
        echo "✓ Successfully merged!"
        echo "  → $target_dir"
        echo ""
        return 0
    else
        echo "✗ Failed to merge!"
        echo ""
        # Clean up failed merge directory
        rm -rf "$target_dir"
        return 2
    fi
}

# Main execution
START_TIME=$(date +%s)
MERGED_COUNT=0
FAILED_COUNT=0
SKIPPED_COUNT=0

echo "Total checkpoints to process: ${#CHECKPOINTS[@]}"
echo ""

for checkpoint in "${CHECKPOINTS[@]}"; do
    merge_checkpoint "$checkpoint"
    result=$?

    case $result in
        0)
            ((MERGED_COUNT++))
            ;;
        1)
            ((SKIPPED_COUNT++))
            ;;
        2)
            ((FAILED_COUNT++))
            ;;
    esac
done

END_TIME=$(date +%s)
DURATION=$((END_TIME - START_TIME))

echo "============================================"
echo "✓ Merging complete!"
echo "============================================"
echo "Successfully merged: $MERGED_COUNT"
echo "Already merged (skipped): $SKIPPED_COUNT"
echo "Failed/Missing: $FAILED_COUNT"
echo "Total time: ${DURATION}s"
echo "============================================"
echo ""

# List all merged checkpoints
echo "Merged checkpoints available:"
find checkpoints -name "global_step_*_merged" -type d | sort | while read dir; do
    size=$(du -sh "$dir" 2>/dev/null | cut -f1)
    echo "  [$size] $dir"
done
