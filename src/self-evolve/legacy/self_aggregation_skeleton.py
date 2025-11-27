"""
Self-Evolve with Skeleton-based Mutation for SQL Generation

Key improvements over RSA:
1. Extract skeleton after round 0 (structural template)
2. Mutation focuses on specific SQL parts (WHERE, SELECT, JOIN, etc.)
3. LLM confidence scoring for selection (no gold answer leakage)
4. Systematic exploration of SQL structure space

Flow:
- Iter 0: Generate K candidates (elicit)
- Skeleton: Extract SQL skeleton from best candidate
- Iter 1+: Generate mutations targeting different SQL parts
         -> Score with LLM confidence
         -> Select top candidates
         -> Continue

Usage:
    from self_aggregation_skeleton import skeleton_evolve_loop
"""

import sys
import os
import sqlite3
import re
import random
import numpy as np
import json
import pickle
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor
from func_timeout import func_timeout, FunctionTimedOut

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

# Add src to path for prompt import
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from prompt.skeleton_mutation import (
    build_skeleton_extract_prompt,
    build_mutation_prompt,
    build_confidence_prompt,
    build_aggregate_with_confidence_prompt,
    get_mutation_targets_for_iteration,
    parse_confidence_score,
    MUTATION_TARGETS,
)
from config import create_llm
from prompt.evolve import build_elicit_prompt


# ==============================================================================
# SQL Execution Utilities (reused from v2)
# ==============================================================================

def extract_sql_from_response(response: str) -> str:
    """Extract SQL query from model response."""
    pattern = r"```sql\s*(.*?)\s*```"
    matches = re.findall(pattern, response, re.DOTALL | re.IGNORECASE)
    if matches:
        return matches[-1].strip()

    pattern = r"<answer>\s*(.*?)\s*</answer>"
    matches = re.findall(pattern, response, re.DOTALL | re.IGNORECASE)
    if matches:
        sql = matches[-1].strip()
        sql = re.sub(r"```sql\s*", "", sql, flags=re.IGNORECASE)
        sql = re.sub(r"\s*```", "", sql)
        return sql.strip()

    pattern = r"(SELECT\s+.+?)(?:;|$)"
    matches = re.findall(pattern, response, re.DOTALL | re.IGNORECASE)
    if matches:
        return matches[-1].strip()

    return response.strip()


def execute_sql_check(db_path: str, sql: str, timeout: float = 30.0) -> Dict[str, Any]:
    """Execute SQL and check syntax + result."""
    result = {
        'sql': sql,
        'syntax_valid': False,
        'has_result': False,
        'num_rows': 0,
        'error_msg': None,
        'timeout': False,
    }

    if not sql or not sql.strip():
        result['error_msg'] = 'Empty SQL'
        return result

    def _execute():
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        try:
            cursor.execute(sql)
            rows = cursor.fetchall()
            return rows
        finally:
            conn.close()

    try:
        rows = func_timeout(timeout, _execute)
        result['syntax_valid'] = True
        result['has_result'] = len(rows) > 0
        result['num_rows'] = len(rows)
    except FunctionTimedOut:
        result['timeout'] = True
        result['error_msg'] = 'Execution timeout'
    except Exception as e:
        result['error_msg'] = str(e)

    return result


def get_exec_status_string(exec_info: Dict) -> str:
    """Convert execution info to human-readable string."""
    if exec_info.get('timeout'):
        return "TIMEOUT"
    elif not exec_info.get('syntax_valid'):
        return f"SYNTAX ERROR: {exec_info.get('error_msg', 'unknown')[:50]}"
    elif exec_info.get('has_result'):
        return f"OK, {exec_info.get('num_rows', '?')} rows returned"
    else:
        return "OK, empty result"


# ==============================================================================
# Skeleton Extraction
# ==============================================================================

def extract_skeleton_simple(sql: str) -> str:
    """
    Simple skeleton extraction without LLM.

    Extracts structural pattern from SQL.
    """
    if not sql:
        return ""

    sql = sql.strip().upper()

    # Identify main clauses
    skeleton_parts = []

    # SELECT
    if 'SELECT' in sql:
        if 'DISTINCT' in sql:
            skeleton_parts.append("SELECT DISTINCT [COLUMNS]")
        else:
            skeleton_parts.append("SELECT [COLUMNS]")

    # FROM
    if 'FROM' in sql:
        skeleton_parts.append("FROM [TABLES]")

    # JOIN
    if 'JOIN' in sql:
        if 'LEFT JOIN' in sql:
            skeleton_parts.append("LEFT JOIN [TABLE] ON [CONDITION]")
        elif 'RIGHT JOIN' in sql:
            skeleton_parts.append("RIGHT JOIN [TABLE] ON [CONDITION]")
        elif 'INNER JOIN' in sql:
            skeleton_parts.append("INNER JOIN [TABLE] ON [CONDITION]")
        else:
            skeleton_parts.append("JOIN [TABLE] ON [CONDITION]")

    # WHERE
    if 'WHERE' in sql:
        skeleton_parts.append("WHERE [CONDITIONS]")

    # GROUP BY
    if 'GROUP BY' in sql:
        skeleton_parts.append("GROUP BY [COLUMNS]")

    # HAVING
    if 'HAVING' in sql:
        skeleton_parts.append("HAVING [CONDITION]")

    # ORDER BY
    if 'ORDER BY' in sql:
        skeleton_parts.append("ORDER BY [COLUMNS]")

    # LIMIT
    if 'LIMIT' in sql:
        skeleton_parts.append("LIMIT [N]")

    return " ".join(skeleton_parts) if skeleton_parts else "SELECT [COLUMNS] FROM [TABLE]"


def extract_skeleton_with_llm(
    llm: LLM,
    tokenizer: AutoTokenizer,
    sql: str,
    max_tokens: int = 512,
) -> str:
    """Extract skeleton using LLM for better understanding."""
    prompt = build_skeleton_extract_prompt(sql)
    chat_prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True
    )

    sampling_params = SamplingParams(
        n=1,
        temperature=0.3,
        max_tokens=max_tokens,
    )

    outputs = llm.generate([chat_prompt], sampling_params)
    response = outputs[0].outputs[0].text

    # Extract skeleton from response (try to find pattern)
    skeleton_match = re.search(r'skeleton[:\s]*(.*?)(?:\n\n|mutable|$)', response, re.IGNORECASE | re.DOTALL)
    if skeleton_match:
        return skeleton_match.group(1).strip()

    return extract_skeleton_simple(sql)


# ==============================================================================
# Confidence Scoring
# ==============================================================================

def score_candidates_with_llm(
    llm: LLM,
    tokenizer: AutoTokenizer,
    question: str,
    candidates: List[Dict],
    max_tokens: int = 256,
) -> List[Dict]:
    """
    Score candidates using LLM confidence.

    Args:
        llm: vLLM model
        tokenizer: Tokenizer
        question: Original problem
        candidates: List of dicts with 'sql', 'exec_info'

    Returns:
        Candidates with added 'confidence' scores
    """
    prompts = []
    for cand in candidates:
        sql = cand.get('sql', '')
        exec_info = cand.get('exec_info', {})
        exec_status = get_exec_status_string(exec_info)

        prompt = build_confidence_prompt(question, sql, exec_status)
        chat_prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True
        )
        prompts.append(chat_prompt)

    sampling_params = SamplingParams(
        n=1,
        temperature=0.1,
        max_tokens=max_tokens,
    )

    outputs = llm.generate(prompts, sampling_params)

    # Parse scores
    for cand, output in zip(candidates, outputs):
        response = output.outputs[0].text
        scores = parse_confidence_score(response)
        cand['confidence'] = scores.get('confidence', 5)
        cand['confidence_details'] = scores

    return candidates


def select_by_confidence(
    candidates: List[Dict],
    M: int,
    include_diverse: bool = True,
) -> List[Dict]:
    """
    Select top M candidates by confidence score.

    Args:
        candidates: List with 'confidence' scores
        M: Number to select
        include_diverse: If True, include 1 low-confidence for diversity
    """
    if len(candidates) <= M:
        return candidates

    # Sort by confidence
    sorted_cands = sorted(candidates, key=lambda x: x.get('confidence', 0), reverse=True)

    if include_diverse and M >= 2:
        # Take top M-1 and 1 from bottom half for diversity
        top = sorted_cands[:M-1]
        bottom_half = sorted_cands[len(sorted_cands)//2:]
        if bottom_half:
            diverse = [random.choice(bottom_half)]
            return top + diverse
        return sorted_cands[:M]

    return sorted_cands[:M]


# ==============================================================================
# Core Iteration Logic
# ==============================================================================

def skeleton_evolve_iteration(
    llm: LLM,
    tokenizer: AutoTokenizer,
    problems: List[Dict],
    K: int,
    M: int,
    temperature: float,
    max_tokens: int,
    iteration: int,
    total_iterations: int,
    use_llm_skeleton: bool = False,
    use_llm_confidence: bool = True,
    exec_timeout: float = 30.0,
    seed: Optional[int] = None,
) -> List[Dict]:
    """
    Single iteration of skeleton-based evolution.

    Args:
        llm: vLLM model
        tokenizer: Tokenizer
        problems: List of problem dicts
        K: Number of candidates to generate
        M: Number to select for next iteration
        temperature: Sampling temperature
        max_tokens: Max tokens per generation
        iteration: Current iteration (0-indexed)
        total_iterations: Total T
        use_llm_skeleton: Use LLM for skeleton extraction
        use_llm_confidence: Use LLM for confidence scoring
        exec_timeout: SQL execution timeout
        seed: Random seed
    """
    if seed is not None:
        random.seed(seed)

    requests = []
    mutation_targets = get_mutation_targets_for_iteration(iteration, total_iterations)

    for problem in problems:
        question = problem['orig_prompt']

        if iteration == 0:
            # First iteration: elicit prompt
            prompt = build_elicit_prompt(question)
            chat_prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True
            )
            requests.append(chat_prompt)
        else:
            # Subsequent iterations: mutation prompt
            skeleton = problem.get('skeleton', '')
            candidates = problem.get('selected_candidates', [])

            if candidates:
                # Pick a random candidate from selected as base
                base_cand = random.choice(candidates)
                base_sql = base_cand.get('sql', '')
            else:
                base_sql = ''

            # Build mutation prompt
            target = random.choice(mutation_targets)
            prompt = build_mutation_prompt(question, skeleton, base_sql, target)
            chat_prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True
            )
            requests.append(chat_prompt)

    # Print first prompt example
    if iteration == 0:
        print("\n=== First prompt (ELICIT) ===")
    else:
        print(f"\n=== First prompt (MUTATION target={mutation_targets[0]}) ===")
    print(requests[0][:2000] + "..." if len(requests[0]) > 2000 else requests[0])
    print("=" * 50)

    # Generate K candidates
    sampling_params = SamplingParams(
        n=K,
        temperature=temperature,
        max_tokens=max_tokens,
    )

    print(f"Generating {K} candidates...")
    outputs = llm.generate(requests, sampling_params)

    # Extract responses
    all_responses = []
    for output in outputs:
        responses = [o.text for o in output.outputs]
        all_responses.append(responses)

    if iteration == 0:
        print("\n=== First response example ===")
        print(all_responses[0][0][:1000] + "..." if len(all_responses[0][0]) > 1000 else all_responses[0][0])
        print("=" * 50)

    # Process each problem
    for problem, responses in zip(problems, all_responses):
        db_path = problem.get('db_path')

        # Extract SQL and execute
        candidates = []
        for resp in responses:
            sql = extract_sql_from_response(resp)
            exec_info = {}
            if db_path and os.path.exists(db_path):
                exec_info = execute_sql_check(db_path, sql, exec_timeout)

            candidates.append({
                'sql': sql,
                'raw_response': resp,
                'exec_info': exec_info,
            })

        # After iteration 0: extract skeleton
        if iteration == 0:
            # Find best candidate (syntax valid, has result)
            valid_cands = [c for c in candidates if c['exec_info'].get('syntax_valid')]
            if valid_cands:
                best = max(valid_cands, key=lambda x: (x['exec_info'].get('has_result', False), x['exec_info'].get('num_rows', 0)))
                if use_llm_skeleton:
                    skeleton = extract_skeleton_with_llm(llm, tokenizer, best['sql'])
                else:
                    skeleton = extract_skeleton_simple(best['sql'])
                problem['skeleton'] = skeleton
            else:
                # Fallback: use first candidate
                problem['skeleton'] = extract_skeleton_simple(candidates[0]['sql']) if candidates else ""

        # Score candidates with LLM confidence
        if use_llm_confidence and candidates:
            candidates = score_candidates_with_llm(
                llm, tokenizer, problem['orig_prompt'], candidates
            )

        # Select top M for next iteration
        problem['selected_candidates'] = select_by_confidence(candidates, M)

        # Store all candidates
        history = problem.get('candidate_history', [])
        history.append(candidates)
        problem['candidate_history'] = history
        problem['candidates'] = responses

    return problems


# ==============================================================================
# Checkpointing (reused)
# ==============================================================================

def load_latest_checkpoint(checkpoint_dir: str):
    """Load the latest iteration checkpoint."""
    checkpoint_dir = Path(checkpoint_dir)

    pattern = re.compile(r"iter_(\d+)\.pkl$")
    max_iter = -1
    latest_file = None

    if not checkpoint_dir.exists():
        return None, -1

    for file in checkpoint_dir.iterdir():
        if file.is_file():
            match = pattern.match(file.name)
            if match:
                i = int(match.group(1))
                if i > max_iter:
                    max_iter = i
                    latest_file = file

    if latest_file is None:
        return None, -1

    with open(latest_file, "rb") as f:
        data = pickle.load(f)

    print(f"Loaded checkpoint from {latest_file} (iteration {max_iter})")
    return data, max_iter


def save_checkpoint(problems: List[Dict], checkpoint_dir: str, iteration: int):
    """Save checkpoint for current iteration."""
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_file = checkpoint_dir / f"iter_{iteration}.pkl"
    with open(checkpoint_file, "wb") as f:
        pickle.dump(problems, f)

    print(f"Saved checkpoint to {checkpoint_file}")


# ==============================================================================
# Main Loop
# ==============================================================================

def skeleton_evolve_loop(
    model_name: str,
    dataset_loader,
    output_dir: str,
    K: int = 8,
    M: int = 4,
    T: int = 5,
    temperature: float = 1.0,
    max_tokens: int = 2048,
    tp_size: int = 4,
    dtype: str = "bfloat16",
    seed: int = 1234,
    resume: bool = False,
    use_llm_skeleton: bool = False,
    use_llm_confidence: bool = True,
    exec_timeout: float = 30.0,
    **dataset_kwargs
):
    """
    Main skeleton-based evolution loop.

    Args:
        model_name: Model path
        dataset_loader: Dataset loader function
        output_dir: Output directory
        K: Candidates per iteration
        M: Selected for next iteration
        T: Total iterations
        temperature: Sampling temperature
        max_tokens: Max tokens
        tp_size: Tensor parallel size
        dtype: Model dtype
        seed: Random seed
        resume: Resume from checkpoint
        use_llm_skeleton: Use LLM for skeleton extraction
        use_llm_confidence: Use LLM for confidence scoring
        exec_timeout: SQL execution timeout
    """
    random.seed(seed)
    np.random.seed(seed)

    # Load model
    print(f"Loading model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, local_files_only=True)

    # Stop tokens
    if "Qwen2.5-" in model_name or "OmniSQL-" in model_name:
        stop_token_ids = [151645]
    elif "qwen3" in model_name.lower() or "Qwen3" in model_name:
        stop_token_ids = None
    else:
        stop_token_ids = [151645]

    print(f"Stop token IDs: {stop_token_ids}")

    llm = create_llm(
        model_name=model_name,
        tp_size=tp_size,
        dtype=dtype,
        seed=seed
    )

    # Load dataset
    print("Loading dataset...")
    dataset = dataset_loader(**dataset_kwargs)

    # Initialize problems
    problems = [
        {
            'orig_prompt': row['prompt'],
            'ground_truth': row['ground_truth'],
            'db_path': row.get('db_path'),
            'instruction': row.get('instruction', ''),
            'candidate_history': [],
            'candidates': [],
            'skeleton': '',
            'selected_candidates': [],
            'db_id': row.get('db_id', ''),
            'question': row.get('question', ''),
            'gold_sql': row.get('gold_sql', ''),
        }
        for row in dataset
    ]

    # Setup output
    os.makedirs(output_dir, exist_ok=True)
    checkpoint_dir = os.path.join(output_dir, 'checkpoints')
    metrics_file = os.path.join(output_dir, 'metrics.jsonl')

    # Resume
    start_iter = 0
    if resume:
        loaded_problems, last_iter = load_latest_checkpoint(checkpoint_dir)
        if loaded_problems is not None:
            problems = loaded_problems
            start_iter = last_iter + 1
            print(f"Resuming from iteration {start_iter}")

    # Print config
    print(f"\n{'='*60}")
    print(f"Skeleton-based Evolution Configuration:")
    print(f"  Model: {model_name}")
    print(f"  K (candidates per iteration): {K}")
    print(f"  M (selected for next): {M}")
    print(f"  T (total iterations): {T}")
    print(f"  Temperature: {temperature}")
    print(f"  Use LLM skeleton: {use_llm_skeleton}")
    print(f"  Use LLM confidence: {use_llm_confidence}")
    print(f"{'='*60}\n")

    # Main loop
    for iteration in range(start_iter, T):
        print(f"\n{'='*60}")
        print(f"Iteration {iteration}/{T-1}")
        print(f"{'='*60}")

        problems = skeleton_evolve_iteration(
            llm=llm,
            tokenizer=tokenizer,
            problems=problems,
            K=K,
            M=M,
            temperature=temperature,
            max_tokens=max_tokens,
            iteration=iteration,
            total_iterations=T,
            use_llm_skeleton=use_llm_skeleton,
            use_llm_confidence=use_llm_confidence,
            exec_timeout=exec_timeout,
            seed=seed + iteration,
        )

        save_checkpoint(problems, checkpoint_dir, iteration)

        # Log metrics
        metrics = {
            'iteration': iteration,
            'K': K,
            'M': M,
            'n_problems': len(problems),
        }
        with open(metrics_file, 'a') as f:
            f.write(json.dumps(metrics) + '\n')

        print(f"Iteration {iteration} completed")

    print(f"\n{'='*60}")
    print(f"Skeleton Evolution Complete!")
    print(f"Results saved to: {output_dir}")
    print(f"{'='*60}\n")

    return problems
