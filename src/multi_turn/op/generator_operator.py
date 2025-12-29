"""
Generator Operator - Prompt generation for elicit, aggregation, and overgen.

Three prompt types:
- elicit: Initial SQL generation (Round 0)
- aggregation: Mutation with multiple candidates (Round 1+)
- overgen: Extra generation for low-valid problems
"""

from typing import List, Dict, Callable, Tuple, Optional


def build_elicit_prompt(
    problem: Dict,
    build_elicit_fn: Callable,
    render_prompt_fn: Callable,
) -> str:
    """
    Build elicit prompt for initial generation (Round 0).

    Args:
        problem: Problem dict with 'orig_prompt'
        build_elicit_fn: Function to build raw elicit prompt
        render_prompt_fn: Function to render with chat template

    Returns:
        Formatted prompt string
    """
    question = problem['orig_prompt']
    prompt = build_elicit_fn(question)
    return render_prompt_fn(prompt, phase="elicit")


def build_aggregated_prompt(
    problem: Dict,
    candidates: List[Dict],
    aggregated_mutation_fn: Callable,
    render_prompt_fn: Callable,
) -> str:
    """
    Build aggregated mutation prompt (Round 1+).

    Each candidate has its own targets, analysis, and action from critic.

    Args:
        problem: Problem dict with 'orig_prompt'
        candidates: List of candidates with targets/reasoning/issues
        aggregated_mutation_fn: Function to build aggregated prompt
        render_prompt_fn: Function to render with chat template

    Returns:
        Formatted prompt string
    """
    question = problem['orig_prompt']
    prompt = aggregated_mutation_fn(question=question, candidates=candidates)
    return render_prompt_fn(prompt, phase="aggregate")


def run_overgen(
    problems: List[Dict],
    K: int,
    rollout_multiplier: int,
    generate_fn: Callable,
    execute_fn: Callable,
    build_prompt_fn: Callable,
    temperature: float,
    max_tokens: int,
    iteration: int,
    logger=None,
) -> int:
    """
    Run over-generation for problems with low valid count.

    Overgen is simply re-elicit: generate more candidates using the same prompt.
    """
    if rollout_multiplier <= 1:
        return 0

    # Find problems needing overgen
    overgen_indices = [
        i for i, p in enumerate(problems)
        if not p.get('early_stop', False) and p['pool'].valid_size <= K // 2
    ]

    if not overgen_indices:
        if logger:
            logger.info(f"[Skip] Over-gen: All problems have valid_size > {K//2}")
        return 0

    # Build prompts (same as elicit - no base candidate needed)
    overgen_prompts = []
    for prob_idx in overgen_indices:
        problem = problems[prob_idx]
        prompt = build_prompt_fn(problem, iteration)
        overgen_prompts.append(prompt)

    if not overgen_prompts:
        return 0

    extra_K = (rollout_multiplier - 1) * K
    if logger:
        logger.info(f"[vLLM] Over-gen: {len(overgen_prompts)} problems, {extra_K} each...")

    # Generate
    extra_responses = generate_fn(overgen_prompts, extra_K, temperature, max_tokens)

    # Map back to original indices
    extra_responses_full = [[] for _ in problems]
    for i, resp in zip(overgen_indices, extra_responses):
        extra_responses_full[i] = resp

    # Execute
    n_extra = execute_fn(problems, extra_responses_full, source="overgen", iteration=iteration)

    if logger:
        logger.detail(f"Added {n_extra} over-gen candidates")

    return n_extra
