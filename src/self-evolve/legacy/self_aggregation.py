"""
Self-Evolve with Self-Aggregation for SQL Generation (v2)

Key improvements:
1. Distinct prompts: elicit (first round) vs aggregation (subsequent rounds)
2. SQL execution-based confidence: syntax check + has_result
3. Selection based on execution results (not random)
4. Configurable context window

Flow:
- Iter 0: Generate K candidates using elicit prompt
- Iter 1+: Execute candidates -> get exec info -> select top M -> aggregation prompt -> generate K new
"""

import sys
import os
import sqlite3
from func_timeout import func_timeout, FunctionTimedOut

# Add src to path for prompt import
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from typing import List, Dict, Any, Optional, Tuple
import json
import re
import random
import numpy as np
from pathlib import Path
from tqdm import tqdm
import pickle

from prompt.evolve import build_elicit_prompt, build_aggregation_prompt
from config import create_llm


# ==============================================================================
# SQL Execution & Syntax Check
# ==============================================================================

def extract_sql_from_response(response: str) -> str:
    """Extract SQL query from model response."""
    # Try to find SQL in code block
    pattern = r"```sql\s*(.*?)\s*```"
    matches = re.findall(pattern, response, re.DOTALL | re.IGNORECASE)
    if matches:
        return matches[-1].strip()

    # Try to find SQL in answer tags
    pattern = r"<answer>\s*(.*?)\s*</answer>"
    matches = re.findall(pattern, response, re.DOTALL | re.IGNORECASE)
    if matches:
        sql = matches[-1].strip()
        # Remove ```sql``` if present inside answer tags
        sql = re.sub(r"```sql\s*", "", sql, flags=re.IGNORECASE)
        sql = re.sub(r"\s*```", "", sql)
        return sql.strip()

    # Fallback: try to find SELECT statement
    pattern = r"(SELECT\s+.+?)(?:;|$)"
    matches = re.findall(pattern, response, re.DOTALL | re.IGNORECASE)
    if matches:
        return matches[-1].strip()

    return response.strip()


def execute_sql_check(db_path: str, sql: str, timeout: float = 30.0) -> Dict[str, Any]:
    """
    Execute SQL and check syntax + result (without comparing to gold).

    Returns:
        Dict with keys:
            - sql: original SQL
            - syntax_valid: bool
            - has_result: bool
            - num_rows: int (if has_result)
            - error_msg: str (if syntax error)
            - timeout: bool
    """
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


def execute_candidates_parallel(
    candidates: List[str],
    db_path: str,
    timeout: float = 30.0,
    num_workers: int = 8
) -> List[Dict[str, Any]]:
    """Execute multiple SQL candidates in parallel."""
    results = []

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = [
            executor.submit(execute_sql_check, db_path, extract_sql_from_response(cand), timeout)
            for cand in candidates
        ]
        for future in futures:
            results.append(future.result())

    return results


# ==============================================================================
# Selection Strategy
# ==============================================================================

def select_top_candidates(
    candidates_with_exec: List[Dict[str, Any]],
    M: int,
    strategy: str = 'best_first'
) -> List[Dict[str, Any]]:
    """
    Select top M candidates based on execution results.

    Strategies:
        - 'best_first': Sort by (has_result, syntax_valid, num_rows), take top M
        - 'diverse': Take mix of successful and failed for diversity

    Args:
        candidates_with_exec: List of execution result dicts
        M: Number to select
        strategy: Selection strategy

    Returns:
        Selected candidates (with exec info)
    """
    if len(candidates_with_exec) <= M:
        return candidates_with_exec

    if strategy == 'best_first':
        # Sort: has_result > syntax_valid > invalid
        def sort_key(c):
            if c.get('has_result'):
                return (3, c.get('num_rows', 0))
            elif c.get('syntax_valid'):
                return (2, 0)
            elif c.get('timeout'):
                return (1, 0)
            else:
                return (0, 0)

        sorted_cands = sorted(candidates_with_exec, key=sort_key, reverse=True)
        return sorted_cands[:M]

    elif strategy == 'diverse':
        # Take a mix: prioritize successful ones but include some failed for learning
        successful = [c for c in candidates_with_exec if c.get('has_result')]
        valid_empty = [c for c in candidates_with_exec if c.get('syntax_valid') and not c.get('has_result')]
        failed = [c for c in candidates_with_exec if not c.get('syntax_valid')]

        selected = []
        # Take as many successful as possible (up to M-1 to leave room for 1 failed)
        n_successful = min(len(successful), M - 1) if failed else min(len(successful), M)
        selected.extend(successful[:n_successful])

        # Fill rest with valid_empty, then failed
        remaining = M - len(selected)
        if remaining > 0:
            selected.extend(valid_empty[:remaining])
            remaining = M - len(selected)
        if remaining > 0:
            selected.extend(failed[:remaining])

        return selected[:M]

    else:
        # Default: random
        return random.sample(candidates_with_exec, M)


# ==============================================================================
# Prompt Building
# ==============================================================================

def make_chat_message(question: str) -> List[Dict]:
    """Create chat message format."""
    return [{"role": "user", "content": question}]


def make_chat_prompt(tokenizer: AutoTokenizer, messages: List[Dict]) -> str:
    """Apply chat template."""
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def render_chat_template(tokenizer: AutoTokenizer, prompt: str) -> str:
    """Render a single prompt as chat template."""
    chat_message = make_chat_message(prompt)
    return make_chat_prompt(tokenizer, chat_message)


def build_prompt_v2(
    tokenizer: AutoTokenizer,
    question: str,
    candidates_with_exec: Optional[List[Dict[str, Any]]],
    iteration: int,
) -> str:
    """
    Build prompt based on iteration.

    - Iter 0: Use elicit prompt (generate from scratch)
    - Iter 1+: Use aggregation prompt (with execution info)
    """
    if iteration == 0 or not candidates_with_exec:
        # First iteration: elicit prompt
        prompt = build_elicit_prompt(question)
    else:
        # Subsequent iterations: aggregation prompt with exec info
        prompt = build_aggregation_prompt(question, candidates_with_exec)

    return render_chat_template(tokenizer, prompt)


# ==============================================================================
# Context & History Management
# ==============================================================================

def manage_context_window(
    history: List[List[Dict]],
    new_candidates: List[Dict],
    context_window: int
) -> List[List[Dict]]:
    """
    Manage context window for candidate history.
    Now stores exec info along with candidates.
    """
    if context_window == 1:
        return [new_candidates]
    elif context_window == -1:
        return history + [new_candidates]
    else:
        updated = history + [new_candidates]
        return updated[-context_window:]


def flatten_candidates_with_exec(history: List[List[Dict]]) -> List[Dict]:
    """Flatten all candidates from history into a single pool."""
    all_candidates = []
    for candidates in history:
        all_candidates.extend(candidates)
    return all_candidates


# ==============================================================================
# Main Iteration Logic
# ==============================================================================

def self_evolve_iteration_v2(
    llm: LLM,
    tokenizer: AutoTokenizer,
    problems: List[Dict],
    K: int,
    M: int,
    temperature: float,
    max_tokens: int,
    context_window: int,
    iteration: int,
    selection_strategy: str = 'best_first',
    exec_timeout: float = 30.0,
    seed: Optional[int] = None,
) -> List[Dict]:
    """
    Single iteration of self-evolve v2.

    Flow:
    1. If iter > 0: Execute previous candidates, get exec info
    2. Select top M candidates based on exec results
    3. Build prompts (elicit for iter 0, aggregation for iter 1+)
    4. Generate K new candidates
    """
    requests = []

    # Step 1 & 2: Execute and select (for iter > 0)
    if iteration > 0:
        print(f"Executing candidates from previous iteration...")
        for problem in tqdm(problems, desc="Executing SQL"):
            candidate_history = problem.get('candidate_history', [])
            if not candidate_history:
                problem['selected_candidates'] = None
                continue

            # Get all candidates from history
            all_candidates = flatten_candidates_with_exec(candidate_history)

            # Execute each candidate
            db_id = problem['ground_truth']['db_id']
            db_path = problem.get('db_path')

            if db_path and os.path.exists(db_path):
                # Execute and get exec info
                raw_candidates = [c.get('sql', c) if isinstance(c, dict) else c for c in all_candidates]
                exec_results = execute_candidates_parallel(raw_candidates, db_path, exec_timeout)

                # Merge exec info
                candidates_with_exec = []
                for cand, exec_info in zip(all_candidates, exec_results):
                    if isinstance(cand, dict):
                        merged = {**cand, **exec_info}
                    else:
                        merged = exec_info
                    candidates_with_exec.append(merged)

                # Select top M
                selected = select_top_candidates(candidates_with_exec, M, selection_strategy)
                problem['selected_candidates'] = selected
            else:
                # No db_path, fall back to random selection
                if seed is not None:
                    random.seed(seed)
                if len(all_candidates) > M:
                    selected = random.sample(all_candidates, M)
                else:
                    selected = all_candidates
                # Wrap in exec info format
                problem['selected_candidates'] = [
                    {'sql': c.get('sql', c) if isinstance(c, dict) else c,
                     'syntax_valid': True, 'has_result': True, 'num_rows': -1}
                    for c in selected
                ]

    # Step 3: Build prompts
    for problem in problems:
        question = problem['orig_prompt']
        selected = problem.get('selected_candidates')

        prompt = build_prompt_v2(tokenizer, question, selected, iteration)
        requests.append(prompt)

    # Step 4: Generate K new candidates
    sampling_params = SamplingParams(
        n=K,
        temperature=temperature,
        max_tokens=max_tokens
    )

    if iteration == 0:
        print("\n=== First prompt example (ELICIT) ===")
        print(requests[0][:2000] + "..." if len(requests[0]) > 2000 else requests[0])
        print("=" * 50)
    elif iteration == 1:
        print("\n=== First prompt example (AGGREGATION) ===")
        print(requests[0][:3000] + "..." if len(requests[0]) > 3000 else requests[0])
        print("=" * 50)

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

    # Update problems with new candidates
    for problem, responses in zip(problems, all_responses):
        # Store as dicts with sql field
        new_candidates = [{'sql': resp, 'raw_response': resp} for resp in responses]

        old_history = problem.get('candidate_history', [])
        new_history = manage_context_window(old_history, new_candidates, context_window)
        problem['candidate_history'] = new_history
        problem['candidates'] = responses  # Keep raw for compatibility

    return problems


# ==============================================================================
# Checkpointing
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
# Evaluation
# ==============================================================================

def evaluate_candidates(
    candidates: List[str],
    ground_truth: Dict,
    evaluator_fn,
) -> Dict[str, Any]:
    """Evaluate K candidates against ground truth."""
    correct_bools = [evaluator_fn(cand, ground_truth, continuous=False) for cand in candidates]

    mean_acc = float(sum(correct_bools) / max(1, len(correct_bools)))
    pass_at_k = float(1.0 if any(correct_bools) else 0.0)

    return {
        "pred_accuracies": [int(b) for b in correct_bools],
        "mean_acc": mean_acc,
        "pass_at_k": pass_at_k,
    }


def evaluate_iteration(
    problems: List[Dict],
    evaluator_fn,
    num_workers: int = 48,
) -> Dict[str, float]:
    """Evaluate all problems for current iteration."""
    mean_accs = []
    pass_at_ks = []

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = []
        for problem in problems:
            candidates = problem.get('candidates', [])
            ground_truth = problem['ground_truth']
            futures.append(
                executor.submit(evaluate_candidates, candidates, ground_truth, evaluator_fn)
            )

        for future in tqdm(futures, desc="Evaluating"):
            result = future.result()
            mean_accs.append(result['mean_acc'])
            pass_at_ks.append(result['pass_at_k'])

    return {
        "mean_acc": sum(mean_accs) / max(1, len(mean_accs)),
        "pass_at_k": sum(pass_at_ks) / max(1, len(pass_at_ks)),
        "n_samples": len(mean_accs),
    }


# ==============================================================================
# Main Loop
# ==============================================================================

def self_evolve_loop_v2(
    model_name: str,
    dataset_loader,
    output_dir: str,
    K: int = 8,
    M: int = 4,
    T: int = 5,
    context_window: int = 1,
    temperature: float = 1.0,
    max_tokens: int = 2048,
    tp_size: int = 4,
    dtype: str = "bfloat16",
    seed: int = 1234,
    evaluator_fn=None,
    resume: bool = False,
    selection_strategy: str = 'best_first',
    exec_timeout: float = 30.0,
    **dataset_kwargs
):
    """
    Main self-evolve loop v2 with execution-based selection.

    Args:
        model_name: HuggingFace model path
        dataset_loader: Function to load dataset
        output_dir: Output directory for results
        K: Number of rollouts to generate per iteration
        M: Number of candidates to sample for aggregation
        T: Number of iterations
        context_window: Context window size (1=Markovian, -1=all)
        temperature: Sampling temperature
        max_tokens: Max tokens per generation
        tp_size: Tensor parallel size
        dtype: Model dtype
        seed: Random seed
        evaluator_fn: Evaluation function
        resume: Whether to resume from checkpoint
        selection_strategy: 'best_first' or 'diverse'
        exec_timeout: SQL execution timeout in seconds
        **dataset_kwargs: Additional kwargs for dataset loader
    """
    # Setup
    random.seed(seed)
    np.random.seed(seed)

    # Load model
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    llm = create_llm(
        model_name=model_name,
        tp_size=tp_size,
        dtype=dtype,
        seed=seed
    )

    # Load dataset
    print(f"Loading dataset...")
    dataset = dataset_loader(**dataset_kwargs)

    # Initialize problems
    problems = [
        {
            'orig_prompt': row['prompt'],
            'ground_truth': row['ground_truth'],
            'db_path': row.get('db_path'),  # Path to SQLite database
            'instruction': row.get('instruction', ''),
            'candidate_history': [],
            'candidates': [],
        }
        for row in dataset
    ]

    # Setup output
    os.makedirs(output_dir, exist_ok=True)
    checkpoint_dir = os.path.join(output_dir, 'checkpoints')
    metrics_file = os.path.join(output_dir, 'metrics.jsonl')

    # Resume logic
    start_iter = 0
    if resume:
        loaded_problems, last_iter = load_latest_checkpoint(checkpoint_dir)
        if loaded_problems is not None:
            problems = loaded_problems
            start_iter = last_iter + 1
            print(f"Resuming from iteration {start_iter}")

    # Main loop
    print(f"\n{'='*60}")
    print(f"Self-Evolve v2 Configuration:")
    print(f"  Model: {model_name}")
    print(f"  K (rollouts per iteration): {K}")
    print(f"  M (samples for aggregation): {M}")
    print(f"  T (total iterations): {T}")
    print(f"  Context window: {context_window}")
    print(f"  Temperature: {temperature}")
    print(f"  Selection strategy: {selection_strategy}")
    print(f"  Exec timeout: {exec_timeout}s")
    print(f"{'='*60}\n")

    for iteration in range(start_iter, T):
        print(f"\n{'='*60}")
        print(f"Iteration {iteration}/{T-1}")
        print(f"{'='*60}")

        # Generate candidates
        problems = self_evolve_iteration_v2(
            llm=llm,
            tokenizer=tokenizer,
            problems=problems,
            K=K,
            M=M,
            temperature=temperature,
            max_tokens=max_tokens,
            context_window=context_window,
            iteration=iteration,
            selection_strategy=selection_strategy,
            exec_timeout=exec_timeout,
            seed=seed + iteration,
        )

        # Save checkpoint
        save_checkpoint(problems, checkpoint_dir, iteration)

        # Evaluate if evaluator provided
        if evaluator_fn is not None:
            metrics = evaluate_iteration(problems, evaluator_fn)
            metrics['iteration'] = iteration
            metrics['K'] = K
            metrics['M'] = M

            print(f"\nIteration {iteration} Results:")
            print(f"  Mean Accuracy: {metrics['mean_acc']:.4f}")
            print(f"  Pass@{K}: {metrics['pass_at_k']:.4f}")

            with open(metrics_file, 'a') as f:
                f.write(json.dumps(metrics) + '\n')

    print(f"\n{'='*60}")
    print(f"Self-Evolve v2 Complete!")
    print(f"Results saved to: {output_dir}")
    print(f"{'='*60}\n")

    return problems


# ==============================================================================
# Legacy compatibility
# ==============================================================================

# Keep old functions for backward compatibility
def uniform_sample(candidates: List[str], M: int, seed: Optional[int] = None) -> List[str]:
    """Legacy: Uniformly sample M candidates."""
    if seed is not None:
        random.seed(seed)
    if len(candidates) <= M:
        return candidates
    return random.sample(candidates, M)


def self_evolve_loop(
    model_name: str,
    dataset_loader,
    output_dir: str,
    **kwargs
):
    """Legacy wrapper - calls v2 with default settings."""
    return self_evolve_loop_v2(
        model_name=model_name,
        dataset_loader=dataset_loader,
        output_dir=output_dir,
        **kwargs
    )
