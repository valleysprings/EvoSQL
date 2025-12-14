"""
Skeleton Utility Functions - Extraction, Verification, Consistency Check.

Shared utilities for skeleton-based self-evolve.
"""

import os
import yaml
from typing import List, Dict, Callable
from collections import Counter


# ============================================================
# Configuration Loading
# ============================================================

def load_llm_config() -> Dict:
    """Load LLM config from yaml file."""
    config_path = os.path.join(os.path.dirname(__file__), '../config/llm_config.yaml')
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    return {}


# Load config once at module level
_LLM_CONFIG = load_llm_config()

# Default values from config
DEFAULT_SKELETON_TEMPERATURE = _LLM_CONFIG.get('skeleton_extraction', {}).get('temperature', 0.3)
DEFAULT_SKELETON_MAX_TOKENS = _LLM_CONFIG.get('skeleton_extraction', {}).get('max_tokens', 512)
DEFAULT_VERIFIER_TEMPERATURE = _LLM_CONFIG.get('verifier', {}).get('temperature', 0.1)
DEFAULT_VERIFIER_MAX_TOKENS = _LLM_CONFIG.get('verifier', {}).get('max_tokens', 256)
DEFAULT_EXEC_TIMEOUT = _LLM_CONFIG.get('sql_execution', {}).get('timeout', 30.0)

# Consistency thresholds
DEFAULT_VALID_RATIO_THRESHOLD = _LLM_CONFIG.get('consistency', {}).get('valid_ratio_threshold', 0.9)
DEFAULT_CONSISTENCY_THRESHOLD = _LLM_CONFIG.get('consistency', {}).get('consistency_threshold', 0.9)


# ============================================================
# Skeleton Extraction
# ============================================================

def extract_skeleton(sql: str) -> str:
    """
    Extract structural skeleton from SQL.
    Keeps clause structure, replaces specific values with placeholders.

    Args:
        sql: SQL query string

    Returns:
        Skeleton template string
    """
    if not sql:
        return ""

    sql_upper = sql.strip().upper()
    skeleton_parts = []

    # Detect subquery
    has_subquery = 'SELECT' in sql_upper[sql_upper.find('FROM'):] if 'FROM' in sql_upper else False

    # SELECT clause
    if 'SELECT' in sql_upper:
        from_idx = sql_upper.find('FROM') if 'FROM' in sql_upper else len(sql_upper)
        select_part = sql_upper[:from_idx]
        if 'DISTINCT' in select_part:
            skeleton_parts.append("SELECT DISTINCT [COLUMNS]")
        elif any(agg in sql_upper for agg in ['COUNT(', 'SUM(', 'AVG(', 'MAX(', 'MIN(']):
            skeleton_parts.append("SELECT [AGGREGATION]")
        else:
            skeleton_parts.append("SELECT [COLUMNS]")

    # FROM clause
    if 'FROM' in sql_upper:
        skeleton_parts.append("FROM [TABLES]")

    # JOIN clauses
    if 'LEFT JOIN' in sql_upper:
        skeleton_parts.append("LEFT JOIN [TABLE] ON [CONDITION]")
    elif 'RIGHT JOIN' in sql_upper:
        skeleton_parts.append("RIGHT JOIN [TABLE] ON [CONDITION]")
    elif 'INNER JOIN' in sql_upper or 'JOIN' in sql_upper:
        skeleton_parts.append("JOIN [TABLE] ON [CONDITION]")

    # WHERE clause
    if 'WHERE' in sql_upper:
        if has_subquery:
            skeleton_parts.append("WHERE [CONDITIONS WITH SUBQUERY]")
        else:
            skeleton_parts.append("WHERE [CONDITIONS]")

    # GROUP BY
    if 'GROUP BY' in sql_upper:
        skeleton_parts.append("GROUP BY [COLUMNS]")

    # HAVING
    if 'HAVING' in sql_upper:
        skeleton_parts.append("HAVING [CONDITION]")

    # ORDER BY
    if 'ORDER BY' in sql_upper:
        skeleton_parts.append("ORDER BY [COLUMNS]")

    # LIMIT
    if 'LIMIT' in sql_upper:
        skeleton_parts.append("LIMIT [N]")

    return " ".join(skeleton_parts) if skeleton_parts else "SELECT [COLUMNS] FROM [TABLE]"


# Alias for backward compatibility
extract_skeleton_simple = extract_skeleton


# ============================================================
# Verifier
# ============================================================

def run_verifier_batch(
    llm,
    problems: List[Dict],
    all_candidates: List[List[Dict]],
    render_prompt_fn: Callable,
    get_status_string_fn: Callable,
    build_verifier_prompt_fn: Callable,
    parse_verifier_score_fn: Callable,
    verifier_temperature: float = None,
    verifier_max_tokens: int = None,
) -> List[List[Dict]]:
    """
    Run LLM verifier on all candidates (shared by skeleton and constrained).

    Args:
        llm: vLLM engine instance
        problems: List of problem dicts
        all_candidates: List of candidate lists (one per problem)
        render_prompt_fn: Function to render prompt to chat format
        get_status_string_fn: Function to get execution status string
        build_verifier_prompt_fn: Function to build verifier prompt
        parse_verifier_score_fn: Function to parse verifier response
        verifier_temperature: Temperature for verifier (default from config)
        verifier_max_tokens: Max tokens for verifier (default from config)

    Returns:
        Updated candidate lists with confidence scores added
    """
    from vllm import SamplingParams

    # Use config defaults if not specified
    if verifier_temperature is None:
        verifier_temperature = DEFAULT_VERIFIER_TEMPERATURE
    if verifier_max_tokens is None:
        verifier_max_tokens = DEFAULT_VERIFIER_MAX_TOKENS

    # Build all prompts at once
    all_prompts = []
    prompt_to_idx = []  # Track (problem_idx, cand_idx) for each prompt

    for prob_idx, (problem, candidates) in enumerate(zip(problems, all_candidates)):
        question = problem['orig_prompt']
        for cand_idx, cand in enumerate(candidates):
            sql = cand.get('sql', '')
            exec_status = get_status_string_fn(cand.get('exec_info', {}))

            prompt = build_verifier_prompt_fn(question, sql, exec_status)
            chat_prompt = render_prompt_fn(prompt)
            all_prompts.append(chat_prompt)
            prompt_to_idx.append((prob_idx, cand_idx))

    if not all_prompts:
        return all_candidates

    # Single batch LLM call for all confidence scoring
    print(f"Running verifier on {len(all_prompts)} candidates...")
    sampling_params = SamplingParams(
        n=1,
        temperature=verifier_temperature,
        max_tokens=verifier_max_tokens
    )
    outputs = llm.generate(all_prompts, sampling_params)

    # Assign scores back to candidates
    for output, (prob_idx, cand_idx) in zip(outputs, prompt_to_idx):
        response = output.outputs[0].text
        scores = parse_verifier_score_fn(response)
        all_candidates[prob_idx][cand_idx]['confidence'] = scores['confidence']
        all_candidates[prob_idx][cand_idx]['verifier_scores'] = scores

    return all_candidates


# ============================================================
# Consistency Check
# ============================================================

def check_consistency(
    candidates: List[Dict],
    consistency_threshold: float = DEFAULT_CONSISTENCY_THRESHOLD,
    valid_ratio_threshold: float = DEFAULT_VALID_RATIO_THRESHOLD,
) -> tuple:
    """
    Check if candidates are consistent enough to skip mutation.

    Simplified logic (removed skeleton_consistency):
    - valid = syntax_valid AND has_result
    - Check valid_ratio and result_consistency only

    Args:
        candidates: List of dicts with 'sql', 'exec_info', 'skeleton'
        consistency_threshold: Min result consistency to be considered consistent
        valid_ratio_threshold: Min ratio of valid candidates (syntax_valid AND has_result)

    Returns:
        (is_consistent, majority_skeleton, stats)
    """
    # Valid = syntax_valid AND has_result
    valid_cands = [c for c in candidates
                   if c.get('exec_info', {}).get('syntax_valid', False)
                   and c.get('exec_info', {}).get('has_result', False)]

    if not valid_cands:
        return False, "", {"valid_ratio": 0, "result_consistency": 0, "n_valid": 0, "n_total": len(candidates)}

    valid_ratio = len(valid_cands) / len(candidates)

    # Check result consistency (among valid candidates only)
    result_hashes = [c.get('exec_info', {}).get('result_hash', 0) for c in valid_cands]
    result_counter = Counter(result_hashes)
    _, result_majority_count = result_counter.most_common(1)[0]
    result_consistency = result_majority_count / len(valid_cands)

    # Get majority skeleton (still useful for mutation targeting, but not for consistency check)
    skeletons = [c.get('skeleton', '') for c in valid_cands]
    skeleton_counter = Counter(skeletons)
    majority_skeleton, _ = skeleton_counter.most_common(1)[0] if skeletons else ("", 0)

    stats = {
        "valid_ratio": valid_ratio,
        "result_consistency": result_consistency,
        "n_valid": len(valid_cands),
        "n_total": len(candidates),
    }

    # Simplified consistency check:
    # 1. High valid ratio (syntax correct AND has result)
    # 2. High result consistency
    is_consistent = (
        valid_ratio >= valid_ratio_threshold and
        result_consistency >= consistency_threshold
    )

    return is_consistent, majority_skeleton, stats
