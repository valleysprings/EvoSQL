#!/bin/bash
# Merge shard results after parallel execution
# Usage: bash merge_shards.sh <base_dir> <num_shards>
set -e

BASE_DIR=${1:?"Usage: $0 <base_dir> <num_shards>"}
NUM_SHARDS=${2:?"Usage: $0 <base_dir> <num_shards>"}

echo "========================================================================"
echo "Merging ${NUM_SHARDS} shards from: ${BASE_DIR}"
echo "========================================================================"

# Merge debug logs
MERGED_DEBUG="${BASE_DIR}/merged_debug.jsonl"
rm -f "$MERGED_DEBUG"

for SHARD_ID in $(seq 0 $((NUM_SHARDS - 1))); do
    SHARD_DIR="${BASE_DIR}/shard_${SHARD_ID}"
    DEBUG_LOG="${SHARD_DIR}/debug.jsonl"

    if [ -f "$DEBUG_LOG" ]; then
        echo "  Adding shard ${SHARD_ID} debug log..."
        cat "$DEBUG_LOG" >> "$MERGED_DEBUG"
    else
        echo "  Warning: shard ${SHARD_ID} debug log not found"
    fi
done

if [ -f "$MERGED_DEBUG" ]; then
    TOTAL_LINES=$(wc -l < "$MERGED_DEBUG")
    echo ""
    echo "✓ Merged debug log: ${MERGED_DEBUG}"
    echo "  Total entries: ${TOTAL_LINES}"
fi

# Merge result JSON files
echo ""
echo "Merging result files..."
MERGED_RESULTS="${BASE_DIR}/merged_results.json"

python3 << EOF
import json
import os
from pathlib import Path

base_dir = "${BASE_DIR}"
num_shards = ${NUM_SHARDS}

all_results = []
for shard_id in range(num_shards):
    shard_dir = Path(base_dir) / f"shard_{shard_id}"
    # Find result JSON files
    for json_file in shard_dir.glob("*_results.json"):
        try:
            with open(json_file) as f:
                data = json.load(f)
                if isinstance(data, list):
                    all_results.extend(data)
                elif isinstance(data, dict):
                    # Handle dict format (add shard info)
                    data['shard_id'] = shard_id
                    all_results.append(data)
            print(f"  Added {json_file.name} from shard {shard_id}")
        except Exception as e:
            print(f"  Warning: Failed to load {json_file}: {e}")

# Save merged results
output_file = "${MERGED_RESULTS}"
with open(output_file, 'w') as f:
    json.dump(all_results, f, indent=2, ensure_ascii=False)
print(f"\n✓ Merged results: {output_file}")
print(f"  Total items: {len(all_results)}")
EOF

echo ""
echo "========================================================================"
echo "✓ Merge completed!"
echo "========================================================================"
