"""
Router Operator - Difficulty assessment and strategy routing.

Handles experience-mode routing (use_experience=True):
- Pre-evaluation: Assess problem difficulty, decide auxiliary groups (Round 0)
- Decide: Next-round strategy based on candidates/experience (Round 1+)
- Experience scoring: Score auxiliary SQL results for usefulness

Prompt templates are in prompt/router.py.
"""

from typing import List, Dict, Any, Optional

from utils.parser.llm import (
    parse_group_strategy,
    parse_adaptive_score_response,
    parse_decide_response,
)
from prompt.router import (
    PRE_EVALUATE_GROUPS_TEMPLATE,
    DECIDE_NEXT_ROUND_TEMPLATE,
    SCORE_EXPERIENCE_TEMPLATE,
)


# =============================================================================
# Prompt Building Functions
# =============================================================================

def build_pre_evaluate_prompt(
    schema: str,
    question: str,
    num_groups: int,
    max_auxiliary: int = 2,
) -> str:
    """Build prompt for pre-evaluation to decide group strategies."""
    return PRE_EVALUATE_GROUPS_TEMPLATE.format(
        schema=schema,
        question=question,
        num_groups=num_groups,
        max_auxiliary=max_auxiliary,
    )


def build_decide_strategy_prompt(
    schema: str,
    question: str,
    candidates: list,
    experience: list,
    num_groups: int,
    max_auxiliary: int = 2,
) -> str:
    """
    Build prompt for deciding next round's generation strategy.

    Args:
        schema: Database schema
        question: Original question
        candidates: Current candidates with scores
        experience: Accumulated experience
        num_groups: Total number of groups
        max_auxiliary: Maximum auxiliary groups allowed

    Returns:
        Formatted prompt string
    """
    # Build candidates summary
    if candidates:
        scored = [c for c in candidates if hasattr(c, 'confidence') and c.confidence > 0]
        if scored:
            avg_score = sum(c.confidence for c in scored) / len(scored)
            high_score = sum(1 for c in scored if c.confidence >= 7)
            low_score = sum(1 for c in scored if c.confidence < 5)
            candidates_summary = f"Total: {len(candidates)}, Scored: {len(scored)}, Avg: {avg_score:.1f}/10\n"
            candidates_summary += f"High (>=7): {high_score}, Low (<5): {low_score}\n"
            # Top issues
            issues = [c.issues for c in scored if hasattr(c, 'issues') and c.issues][:3]
            if issues:
                candidates_summary += "Common issues: " + "; ".join(issues)
        else:
            candidates_summary = f"Total: {len(candidates)}, No scores yet"
    else:
        candidates_summary = "No candidates yet"

    # Build experience summary
    if experience:
        exp_summary = f"Total: {len(experience)} entries\n"
        for i, exp in enumerate(experience[:5], 1):
            purpose = exp.get('purpose', 'check')
            result = exp.get('result', 'N/A')
            score = exp.get('score')
            if isinstance(result, list):
                result_str = f"{len(result)} rows" if result else "Empty"
            else:
                result_str = str(result)[:50]
            score_str = f" (score: {score})" if score else ""
            exp_summary += f"  {i}. [{purpose}]{score_str}: {result_str}\n"
    else:
        exp_summary = "No experience yet"

    return DECIDE_NEXT_ROUND_TEMPLATE.format(
        schema=schema,
        question=question,
        candidates_summary=candidates_summary,
        experience_summary=exp_summary,
        num_groups=num_groups,
        max_auxiliary=max_auxiliary,
    )


def experience_prompt(
    schema: str,
    question: str,
    experience: list,
) -> str:
    """Build prompt for scoring experience only."""
    # Build experience section
    experience_section = ""
    for i, exp in enumerate(experience, 1):
        purpose = exp.get('purpose', 'check')
        desc = exp.get('description', '')
        sql = exp.get('sql', '')
        result = exp.get('result', 'N/A')
        error = exp.get('error')

        # Format result compactly
        if error:
            result_str = f"Error: {error[:100]}"
        elif isinstance(result, list):
            if len(result) == 0:
                result_str = "Empty (0 rows)"
            elif len(result) == 1 and len(result[0]) == 1:
                result_str = str(result[0][0])
            elif len(result) <= 3:
                result_str = str(result)
            else:
                result_str = f"{result[:3]}... ({len(result)} rows)"
        else:
            result_str = str(result)

        experience_section += f"### Experience {i} [{purpose}]\n"
        if desc:
            experience_section += f"Description: {desc}\n"
        experience_section += f"```sql\n{sql}\n```\nResult: {result_str}\n\n"

    if not experience_section:
        experience_section = "No experience to evaluate.\n"

    return SCORE_EXPERIENCE_TEMPLATE.format(
        schema=schema,
        question=question,
        experience_section=experience_section.strip(),
    )


# =============================================================================
# Router Operators
# =============================================================================

def critic_router(
    problems: List[Dict],
    num_groups: int,
    max_auxiliary: int,
    # Prompt rendering
    render_prompt_fn,
    # vLLM
    critic_llm,
    temperature: float = 0.3,
    max_tokens: int = 1024,
    # Optional: for rounds 1+ with candidates/experience
    iteration: Optional[int] = None,
    # Logging
    logger=None,
) -> Dict[int, Dict]:
    """
    Route problems to decide generation strategies.

    Two modes:
    1. Pre-evaluation (iteration=None): Evaluate problem difficulty, no candidates
    2. Decide (iteration>=0): Decide next round strategy based on candidates/experience

    Args:
        problems: List of problem dicts
        num_groups: Number of groups (K // M)
        max_auxiliary: Maximum groups that can generate auxiliary SQL
        render_prompt_fn: Function to render prompt with chat template
        critic_llm: vLLM model for routing
        temperature: Sampling temperature
        max_tokens: Max tokens for response
        iteration: Current iteration (None for pre-eval, int for decide)
        logger: Optional logger

    Returns:
        Dict mapping problem_idx -> strategy dict
    """
    is_preeval = iteration is None
    mode = "Pre-evaluating" if is_preeval else f"Deciding next round strategy for"

    if logger:
        logger.step(f"[Router] {mode} {len(problems)} problems...")

    all_prompts = []
    prompt_indices = []

    for prob_idx, problem in enumerate(problems):
        # Skip early stopped problems (only for decide mode)
        if not is_preeval:
            pool = problem.pool
            if pool.early_stopped:
                continue

        schema = problem.schema
        question = problem.question

        # Build prompt based on mode
        if is_preeval:
            prompt = build_pre_evaluate_prompt(schema, question, num_groups, max_auxiliary)
        else:
            candidates = problem.pool.candidates
            experience = problem.pool.get_experience(iteration)
            prompt = build_decide_strategy_prompt(
                schema, question, candidates, experience, num_groups, max_auxiliary
            )

        rendered = render_prompt_fn(prompt)
        all_prompts.append(rendered)
        prompt_indices.append(prob_idx)

    if not all_prompts:
        return {}

    from base.llm_exec import execute_with_critic_config
    outputs = execute_with_critic_config(
        critic_llm, all_prompts, temperature, max_tokens
    )

    strategies = {}
    for i, output in enumerate(outputs):
        prob_idx = prompt_indices[i]
        if not getattr(output, 'outputs', None):
            continue
        response = output.outputs[0].text

        if is_preeval:
            parsed = parse_group_strategy(response, num_groups, max_auxiliary)
        else:
            parsed = parse_decide_response(response, num_groups, max_auxiliary)

        strategies[prob_idx] = parsed

    return strategies


def critic_experience(
    problems: List[Dict],
    iteration: int,
    # Prompt rendering
    render_prompt_fn,
    # vLLM
    critic_llm,
    temperature: float = 0.3,
    max_tokens: int = 1024,
    # Limits
    max_experience: int = 8,
    # Logging
    logger=None,
) -> Dict[int, List[Dict]]:
    """
    Get LLM scores for experience (for experience mode).

    Returns raw scoring results without modifying data structures.
    Actual score updates should be done in memory layer.

    Args:
        problems: List of problem dicts
        iteration: Current iteration
        render_prompt_fn: Function to render prompt
        critic_llm: vLLM model
        temperature: Sampling temperature
        max_tokens: Max tokens
        max_experience: Max experience to score per problem
        logger: Optional logger

    Returns:
        Dict mapping prob_idx -> list of score dicts with 'id' and 'usefulness'
    """
    if logger:
        logger.step(f"[Router] Scoring experience...")

    all_prompts = []
    prompt_metadata = []

    for prob_idx, problem in enumerate(problems):
        pool = problem.pool
        if pool.early_stopped:
            continue

        exp = pool.get_experience(iteration)
        if not exp:
            continue

        schema = problem.schema
        question = problem.question
        prompt = experience_prompt(
            schema, question,
            exp[:max_experience]
        )
        rendered = render_prompt_fn(prompt)

        all_prompts.append(rendered)
        prompt_metadata.append({
            'prob_idx': prob_idx,
            'n_experience': len(exp[:max_experience]),
        })

    if not all_prompts:
        return {}

    from base.llm_exec import execute_with_critic_config
    outputs = execute_with_critic_config(
        critic_llm, all_prompts, temperature, max_tokens
    )

    score_results = {}

    for i, output in enumerate(outputs):
        meta = prompt_metadata[i]
        prob_idx = meta['prob_idx']
        if not getattr(output, 'outputs', None):
            continue
        response = output.outputs[0].text

        parsed = parse_adaptive_score_response(response)
        score_results[prob_idx] = parsed.get('experience_scores', [])

    return score_results
