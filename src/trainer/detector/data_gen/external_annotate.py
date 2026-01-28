#!/usr/bin/env python3
"""
External LLM Annotation for Gold Target.

Uses an external large model (e.g., GPT-4, Claude) to annotate the correct
mutation target by comparing pred_sql with gold_sql.

This is more accurate than rule-based detection because:
1. Handles SQL semantic equivalence (different syntax, same result)
2. Understands complex query logic
3. Can reason about the question intent

Usage:
    # Annotate with OpenAI
    python src/multi_turn/trainer/detector/data_gen/external_annotate.py \
        --input data/critic-data/.../all_candidates.jsonl \
        --output data/critic-data/.../annotated.jsonl \
        --provider openai \
        --model gpt-4o

    # Annotate with local vLLM
    python src/multi_turn/trainer/detector/data_gen/external_annotate.py \
        --input data/critic-data/.../all_candidates.jsonl \
        --output data/critic-data/.../annotated.jsonl \
        --provider vllm \
        --model models/qwen3-30b \
        --base-url http://localhost:8000/v1
"""

import os
import sys
import json
import argparse
import asyncio
from pathlib import Path
from typing import Dict, List, Any, Optional
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor

# Add paths
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../..'))


# =============================================================================
# Annotation Prompt
# =============================================================================

ANNOTATION_PROMPT = """You are a SQL expert. Compare the predicted SQL with the gold SQL and identify which clause has the main difference.

{orig_prompt}

## Predicted SQL:
```sql
{pred_sql}
```

## Gold SQL (correct answer):
```sql
{gold_sql}
```

## Execution Results:
- Predicted: {pred_result}
- Gold: {gold_result}

## Your Task:
1. Analyze both SQL queries based on the schema and question above
2. Identify the PRIMARY clause that differs (the most important difference)
3. If the queries are semantically equivalent (produce same result), return "NONE"

## Available Targets:
- SELECT: Column selection, aliases, aggregation functions
- FROM: Table selection
- JOIN: Join type, join conditions, missing/extra joins
- WHERE: Filter conditions, operators, values
- GROUP_BY: Grouping columns
- HAVING: Post-aggregation filters
- ORDER_BY: Sorting columns and direction
- LIMIT: Row limit
- NONE: Queries are equivalent or correct

## Output Format (JSON only):
```json
{{
  "target": "<SELECT|FROM|JOIN|WHERE|GROUP_BY|HAVING|ORDER_BY|LIMIT|NONE>",
  "reasoning": "<brief explanation of the main difference>"
}}
```

Important:
- Focus on the MAIN difference, not minor style differences
- If pred produces wrong results, identify which clause causes the error
- Consider SQL semantic equivalence (e.g., `t.col` vs `col` when unambiguous)
"""


# =============================================================================
# LLM Clients
# =============================================================================

class OpenAIClient:
    """OpenAI-compatible API client (works with OpenAI, Gemini proxy, etc.)."""

    def __init__(
        self,
        model: str = "gpt-4o",
        api_key: str = None,
        base_url: str = None,
    ):
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("Please install openai: pip install openai")

        self.model = model
        kwargs = {}
        if base_url:
            kwargs['base_url'] = base_url
        if api_key:
            kwargs['api_key'] = api_key
        elif os.environ.get("OPENAI_API_KEY"):
            kwargs['api_key'] = os.environ.get("OPENAI_API_KEY")

        self.client = OpenAI(**kwargs)

    def annotate(self, prompt: str) -> Dict:
        """Call API."""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=512,
            )
            return self._parse_response(response.choices[0].message.content)
        except Exception as e:
            return {"target": "GENERAL", "reasoning": f"API error: {e}"}

    def _parse_response(self, text: str) -> Dict:
        """Parse JSON from response."""
        import re
        try:
            # Find JSON in response
            json_match = re.search(r'\{[^{}]*\}', text, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
        except:
            pass
        return {"target": "GENERAL", "reasoning": text}


class VLLMClient:
    """vLLM OpenAI-compatible API client."""

    def __init__(self, model: str, base_url: str = "http://localhost:8000/v1"):
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("Please install openai: pip install openai")

        self.model = model
        self.client = OpenAI(base_url=base_url, api_key="dummy")

    def annotate(self, prompt: str) -> Dict:
        """Call vLLM API."""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=512,
            )
            return self._parse_response(response.choices[0].message.content)
        except Exception as e:
            return {"target": "GENERAL", "reasoning": f"API error: {e}"}

    def _parse_response(self, text: str) -> Dict:
        """Parse JSON from response."""
        import re
        try:
            json_match = re.search(r'\{[^{}]*\}', text, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
        except:
            pass
        return {"target": "GENERAL", "reasoning": text}


# =============================================================================
# Annotation Logic
# =============================================================================

def build_annotation_prompt(entry: Dict) -> str:
    """Build prompt for annotation. Uses orig_prompt which already contains schema + question."""
    return ANNOTATION_PROMPT.format(
        orig_prompt=entry.get('question', ''),  # 'question' field contains orig_prompt with schema
        pred_sql=entry.get('pred_sql', ''),
        gold_sql=entry.get('gold_sql', ''),
        pred_result=str(entry.get('exec_result', 'N/A')),
        gold_result=str(entry.get('gold_result', 'N/A')),
    )


def annotate_entry(entry: Dict, client) -> Dict:
    """Annotate a single entry."""
    # Skip if already correct
    if entry.get('matches_gold', False):
        entry['annotated_target'] = 'NONE'
        entry['annotated_reasoning'] = 'Query is correct'
        return entry

    # Build prompt and call LLM
    prompt = build_annotation_prompt(entry)
    result = client.annotate(prompt)

    # Add annotation to entry
    entry['annotated_target'] = result.get('target', 'GENERAL')
    entry['annotated_reasoning'] = result.get('reasoning', '')

    # Use annotated target as correct_target
    entry['correct_target'] = entry['annotated_target']

    return entry


def annotate_batch(entries: List[Dict], client, workers: int = 4) -> List[Dict]:
    """Annotate a batch of entries in parallel."""
    results = []

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(annotate_entry, e, client) for e in entries]
        for future in tqdm(futures, desc="Annotating"):
            results.append(future.result())

    return results


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="External LLM annotation for gold target")
    parser.add_argument('--input', type=str, required=True,
                       help='Input JSONL file (from filter_critic_data.py or for_critic.py)')
    parser.add_argument('--output', type=str, required=True,
                       help='Output JSONL file with annotations')

    # LLM provider
    parser.add_argument('--provider', type=str, choices=['openai', 'vllm'],
                       default='openai', help='LLM provider (openai supports any OpenAI-compatible API)')
    parser.add_argument('--model', type=str, default='gemini-2.5-flash',
                       help='Model name')
    parser.add_argument('--base-url', type=str, default='https://new.gptgod.cloud/v1',
                       help='Base URL for API')
    parser.add_argument('--api-key', type=str, default=None,
                       help='API key (or set OPENAI_API_KEY env var)')

    # Processing options
    parser.add_argument('--workers', type=int, default=4,
                       help='Number of parallel workers')
    parser.add_argument('--limit', type=int, default=0,
                       help='Limit number of entries to process (0 = all)')
    parser.add_argument('--skip-correct', action='store_true',
                       help='Skip entries where matches_gold=True')

    args = parser.parse_args()

    # Initialize client
    if args.provider == 'openai':
        client = OpenAIClient(model=args.model, base_url=args.base_url, api_key=args.api_key)
    elif args.provider == 'vllm':
        client = VLLMClient(model=args.model, base_url=args.base_url)
    else:
        raise ValueError(f"Unknown provider: {args.provider}")

    # Load data
    print(f"Loading data from {args.input}...")
    entries = []
    with open(args.input, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                entries.append(json.loads(line.strip()))
            except:
                continue

    print(f"Loaded {len(entries)} entries")

    # Filter if needed
    if args.skip_correct:
        entries = [e for e in entries if not e.get('matches_gold', False)]
        print(f"After filtering correct: {len(entries)} entries")

    if args.limit > 0:
        entries = entries[:args.limit]
        print(f"Limited to: {len(entries)} entries")

    # Annotate
    print(f"\nAnnotating with {args.provider}/{args.model}...")
    annotated = annotate_batch(entries, client, workers=args.workers)

    # Save
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        for entry in annotated:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')

    # Statistics
    from collections import Counter
    target_counts = Counter(e.get('annotated_target', 'UNKNOWN') for e in annotated)

    print("\n" + "=" * 60)
    print("Annotation Statistics:")
    print("=" * 60)
    for target, count in sorted(target_counts.items(), key=lambda x: -x[1]):
        pct = count / len(annotated) * 100
        print(f"  {target}: {count} ({pct:.1f}%)")
    print("=" * 60)
    print(f"Output saved to: {output_path}")


if __name__ == '__main__':
    main()
