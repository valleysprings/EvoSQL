"""
Critic Adaptive Operator - Pre-evaluation and scoring for adaptive lineage evolution.

Handles:
- Pre-evaluation: Decide group strategies (auxiliary vs solution)
- Scoring: Score candidates + experience together
- Auxiliary execution: Execute auxiliary SQLs and store in experience
"""

from typing import List, Dict, Any, Callable
from vllm import SamplingParams

from utils.parser.llm import (
    parse_group_strategy,
    parse_auxiliary_sql_response,
    parse_adaptive_score_response,
    parse_decide_response,
)
from memory.score import update_candidate_scores


def pre_evaluate_groups(
    problems: List[Dict],
    num_groups: int,
    max_auxiliary: int,
    # Prompt building
    build_pre_eval_prompt_fn: Callable,
    render_prompt_fn: Callable,
    # vLLM
    critic_llm,
    temperature: float = 0.3,
    max_tokens: int = 1024,
    # Logging
    logger=None,
) -> Dict[int, Dict]:
    """
    Pre-evaluate problems to decide group generation strategies.

    Args:
        problems: List of problem dicts
        num_groups: Number of groups (K // M)
        max_auxiliary: Maximum groups that can generate auxiliary SQL
        build_pre_eval_prompt_fn: Function to build pre-evaluation prompt
        render_prompt_fn: Function to render prompt with chat template
        critic_llm: vLLM model for evaluation
        temperature: Sampling temperature
        max_tokens: Max tokens for response
        logger: Optional logger

    Returns:
        Dict mapping problem_idx -> {
            'difficulty': str,
            'auxiliary_groups': List[int],
            'auxiliary_types': Dict[int, str],
            'suggestions': List[str],
        }
    """
    if logger:
        logger.step(f"[Critic] Pre-evaluating {len(problems)} problems...")

    all_prompts = []
    for problem in problems:
        schema = problem.get('schema', '')
        question = problem.get('question', '')
        prompt = build_pre_eval_prompt_fn(schema, question, num_groups, max_auxiliary)
        rendered = render_prompt_fn(prompt)
        all_prompts.append(rendered)

    sampling_params = SamplingParams(n=1, temperature=temperature, max_tokens=max_tokens)
    outputs = critic_llm.generate(all_prompts, sampling_params)

    strategies = {}
    for i, output in enumerate(outputs):
        response = output.outputs[0].text
        parsed = parse_group_strategy(response, num_groups, max_auxiliary)
        strategies[i] = parsed

    return strategies


def generate_and_execute_auxiliary(
    problem: Dict,
    prob_idx: int,
    n_aux: int,
    aux_type: str,
    suggestions: List[str],
    iteration: int,
    # Prompt building
    build_aux_prompt_fn: Callable,
    render_prompt_fn: Callable,
    # vLLM
    critic_llm,
    temperature: float = 0.3,
    max_tokens: int = 1024,
    # Logging
    logger=None,
):
    """
    Generate auxiliary SQLs and execute them, storing results in experience.

    Args:
        problem: Problem dict
        prob_idx: Problem index
        n_aux: Number of auxiliary SQLs to generate
        aux_type: Type of auxiliary SQL
        suggestions: What to check
        iteration: Current iteration
        build_aux_prompt_fn: Function to build auxiliary generation prompt
        render_prompt_fn: Function to render prompt
        critic_llm: vLLM model
        temperature: Sampling temperature
        max_tokens: Max tokens
        logger: Optional logger
    """
    from utils.eval.sql_execution import execute_sql

    schema = problem.get('schema', '')
    question = problem.get('question', '')

    if not suggestions:
        suggestions = ['General verification needed']

    prompt = build_aux_prompt_fn(schema, question, aux_type, suggestions, n_aux)
    rendered = render_prompt_fn(prompt)

    sampling_params = SamplingParams(n=1, temperature=temperature, max_tokens=max_tokens)
    outputs = critic_llm.generate([rendered], sampling_params)

    response = outputs[0].outputs[0].text
    aux_sqls = parse_auxiliary_sql_response(response)

    if not aux_sqls:
        return

    # Execute and store in experience
    db_path = problem.get('db_path', '')
    if not db_path:
        return

    pool = problem['pool']
    for aux in aux_sqls:
        sql = aux.get('sql', '')
        if not sql:
            continue

        try:
            exec_result = execute_sql(db_path, sql, timeout=10)
            exp = {
                'purpose': aux.get('purpose', 'check'),
                'description': aux.get('description', ''),
                'sql': sql,
                'result': exec_result.get('result', []),
                'error': exec_result.get('error_msg', None),
            }
        except Exception as e:
            exp = {
                'purpose': aux.get('purpose', 'check'),
                'sql': sql,
                'result': None,
                'error': str(e),
            }

        pool.add_experience(exp, iteration, deduplicate=True)


def score_candidates_and_experience(
    problems: List[Dict],
    iteration: int,
    # Prompt building
    build_score_prompt_fn: Callable,
    render_prompt_fn: Callable,
    # vLLM
    critic_llm,
    temperature: float = 0.3,
    max_tokens: int = 2048,
    # Score computation
    gamma: float = 0.9,
    consistency_weight: float = 0.5,
    # Limits
    max_candidates: int = 16,
    max_experience: int = 8,
    # Logging
    logger=None,
) -> int:
    """
    Score candidates and experience together.

    Args:
        problems: List of problem dicts
        iteration: Current iteration
        build_score_prompt_fn: Function to build scoring prompt
        render_prompt_fn: Function to render prompt
        critic_llm: vLLM model
        temperature: Sampling temperature
        max_tokens: Max tokens
        gamma: Decay factor for temporal score
        consistency_weight: Weight for consistency bonus
        max_candidates: Max candidates to score per problem
        max_experience: Max experience to score per problem
        logger: Optional logger

    Returns:
        Number of candidates scored
    """
    if logger:
        logger.step(f"[Critic] Scoring candidates and experience...")

    all_prompts = []
    prompt_metadata = []

    for prob_idx, problem in enumerate(problems):
        pool = problem['pool']
        if pool.early_stopped:
            continue

        # Get valid candidates for scoring
        valid_candidates = [
            c for c in pool.candidates
            if c.get('exec_info', {}).get('syntax_valid', False)
        ]
        if not valid_candidates:
            continue

        # Get experience
        experience = pool.get_experience(iteration)

        schema = problem.get('schema', '')
        question = problem.get('question', '')
        prompt = build_score_prompt_fn(
            schema, question,
            valid_candidates[:max_candidates],
            experience[:max_experience]
        )
        rendered = render_prompt_fn(prompt)

        all_prompts.append(rendered)
        prompt_metadata.append({
            'prob_idx': prob_idx,
            'candidates': valid_candidates[:max_candidates],
            'experience': experience[:max_experience],
        })

    if not all_prompts:
        return 0

    sampling_params = SamplingParams(n=1, temperature=temperature, max_tokens=max_tokens)
    outputs = critic_llm.generate(all_prompts, sampling_params)

    total_scored = 0

    for i, output in enumerate(outputs):
        meta = prompt_metadata[i]
        prob_idx = meta['prob_idx']
        candidates = meta['candidates']
        experience = meta['experience']
        response = output.outputs[0].text

        parsed = parse_adaptive_score_response(response)

        # Update candidate scores
        scored_candidates = []
        for score_info in parsed.get('candidate_scores', []):
            cand_id = score_info.get('id', 0) - 1
            if 0 <= cand_id < len(candidates):
                cand = candidates[cand_id].copy()
                cand['verifier_scores'] = {
                    'syntax': score_info.get('syntax', 5),
                    'schema': score_info.get('schema', 5),
                    'logic': score_info.get('logic', 5),
                    'completeness': score_info.get('completeness', 5),
                }
                avg = sum(cand['verifier_scores'].values()) / 4
                cand['confidence'] = avg
                cand['issues'] = score_info.get('issues', '')
                cand['next_target'] = score_info.get('target', 'GENERAL')
                scored_candidates.append(cand)
                total_scored += 1

        # Update pool with scores
        pool = problems[prob_idx]['pool']
        update_candidate_scores(
            pool.candidates,
            scored_candidates,
            iteration,
            pool._normalize_sql,
            gamma,
            consistency_weight,
        )

        # Update experience scores
        for score_info in parsed.get('experience_scores', []):
            exp_id = score_info.get('id', 0) - 1
            if 0 <= exp_id < len(experience):
                experience[exp_id]['score'] = score_info.get('usefulness', 5)

    return total_scored


def decide_next_round_strategy(
    problems: List[Dict],
    num_groups: int,
    max_auxiliary: int,
    iteration: int,
    # Prompt building
    build_decide_prompt_fn: Callable,
    render_prompt_fn: Callable,
    # vLLM
    critic_llm,
    temperature: float = 0.3,
    max_tokens: int = 1024,
    # Logging
    logger=None,
) -> Dict[int, Dict]:
    """
    Decide next round's generation strategy based on current candidates and experience.

    Args:
        problems: List of problem dicts
        num_groups: Number of groups (K // M)
        max_auxiliary: Maximum groups that can generate auxiliary SQL
        iteration: Current iteration
        build_decide_prompt_fn: Function to build decide prompt
        render_prompt_fn: Function to render prompt with chat template
        critic_llm: vLLM model for decision
        temperature: Sampling temperature
        max_tokens: Max tokens for response
        logger: Optional logger

    Returns:
        Dict mapping problem_idx -> {
            'analysis': str,
            'auxiliary_groups': List[int],
            'auxiliary_types': Dict[int, str],
            'suggestions': List[str],
        }
    """
    if logger:
        logger.step(f"[Critic] Deciding next round strategy for {len(problems)} problems...")

    all_prompts = []
    prompt_indices = []

    for prob_idx, problem in enumerate(problems):
        pool = problem['pool']
        if pool.early_stopped:
            continue

        schema = problem.get('schema', '')
        question = problem.get('question', '')
        candidates = pool.candidates
        experience = pool.get_experience(iteration)

        prompt = build_decide_prompt_fn(
            schema, question, candidates, experience, num_groups, max_auxiliary
        )
        rendered = render_prompt_fn(prompt)
        all_prompts.append(rendered)
        prompt_indices.append(prob_idx)

    if not all_prompts:
        return {}

    sampling_params = SamplingParams(n=1, temperature=temperature, max_tokens=max_tokens)
    outputs = critic_llm.generate(all_prompts, sampling_params)

    strategies = {}
    for i, output in enumerate(outputs):
        prob_idx = prompt_indices[i]
        response = output.outputs[0].text
        parsed = parse_decide_response(response, num_groups, max_auxiliary)
        strategies[prob_idx] = parsed

    return strategies


def score_and_decide_parallel(
    problems: List[Dict],
    num_groups: int,
    max_auxiliary: int,
    iteration: int,
    # Score prompt
    build_score_prompt_fn: Callable,
    # Decide prompt
    build_decide_prompt_fn: Callable,
    # Common
    render_prompt_fn: Callable,
    critic_llm,
    # Score params
    score_temperature: float = 0.3,
    score_max_tokens: int = 2048,
    max_candidates: int = 16,
    max_experience: int = 8,
    gamma: float = 0.9,
    consistency_weight: float = 0.5,
    # Decide params
    decide_temperature: float = 0.3,
    decide_max_tokens: int = 1024,
    # Logging
    logger=None,
) -> tuple:
    """
    Run scoring and deciding in parallel using a single vLLM batch call.

    This combines score_candidates_and_experience and decide_next_round_strategy
    into one vLLM call for efficiency.

    Args:
        problems: List of problem dicts
        num_groups: Number of groups (K // M)
        max_auxiliary: Maximum auxiliary groups
        iteration: Current iteration
        build_score_prompt_fn: Function to build scoring prompt
        build_decide_prompt_fn: Function to build decide prompt
        render_prompt_fn: Function to render prompt
        critic_llm: vLLM model
        score_temperature: Temperature for scoring
        score_max_tokens: Max tokens for scoring
        max_candidates: Max candidates to score
        max_experience: Max experience to score
        gamma: Decay factor for temporal score
        consistency_weight: Weight for consistency bonus
        decide_temperature: Temperature for deciding
        decide_max_tokens: Max tokens for deciding
        logger: Optional logger

    Returns:
        Tuple of (total_scored, strategies_dict)
    """
    if logger:
        logger.step(f"[Critic] Parallel Score + Decide for {len(problems)} problems...")

    # Build all prompts
    all_prompts = []
    prompt_metadata = []  # (prob_idx, 'score' or 'decide', extra_data)

    for prob_idx, problem in enumerate(problems):
        pool = problem['pool']
        if pool.early_stopped:
            continue

        schema = problem.get('schema', '')
        question = problem.get('question', '')

        # Score prompt
        valid_candidates = [
            c for c in pool.candidates
            if c.get('exec_info', {}).get('syntax_valid', False)
        ]
        if valid_candidates:
            experience = pool.get_experience(iteration)
            prompt = build_score_prompt_fn(
                schema, question,
                valid_candidates[:max_candidates],
                experience[:max_experience]
            )
            rendered = render_prompt_fn(prompt)
            all_prompts.append(rendered)
            prompt_metadata.append({
                'prob_idx': prob_idx,
                'type': 'score',
                'candidates': valid_candidates[:max_candidates],
                'experience': experience[:max_experience],
            })

        # Decide prompt
        candidates = pool.candidates
        experience = pool.get_experience(iteration)
        prompt = build_decide_prompt_fn(
            schema, question, candidates, experience, num_groups, max_auxiliary
        )
        rendered = render_prompt_fn(prompt)
        all_prompts.append(rendered)
        prompt_metadata.append({
            'prob_idx': prob_idx,
            'type': 'decide',
        })

    if not all_prompts:
        return 0, {}

    # Single batch call - use max of both max_tokens
    max_tokens = max(score_max_tokens, decide_max_tokens)
    temperature = max(score_temperature, decide_temperature)  # Use higher temp
    sampling_params = SamplingParams(n=1, temperature=temperature, max_tokens=max_tokens)
    outputs = critic_llm.generate(all_prompts, sampling_params)

    # Process results
    total_scored = 0
    strategies = {}

    for i, output in enumerate(outputs):
        meta = prompt_metadata[i]
        prob_idx = meta['prob_idx']
        response = output.outputs[0].text

        if meta['type'] == 'score':
            # Process score response
            candidates = meta['candidates']
            experience = meta['experience']
            parsed = parse_adaptive_score_response(response)

            # Update candidate scores
            scored_candidates = []
            for score_info in parsed.get('candidate_scores', []):
                cand_id = score_info.get('id', 0) - 1
                if 0 <= cand_id < len(candidates):
                    cand = candidates[cand_id].copy()
                    cand['verifier_scores'] = {
                        'syntax': score_info.get('syntax', 5),
                        'schema': score_info.get('schema', 5),
                        'logic': score_info.get('logic', 5),
                        'completeness': score_info.get('completeness', 5),
                    }
                    avg = sum(cand['verifier_scores'].values()) / 4
                    cand['confidence'] = avg
                    cand['issues'] = score_info.get('issues', '')
                    cand['next_target'] = score_info.get('target', 'GENERAL')
                    scored_candidates.append(cand)
                    total_scored += 1

            # Update pool with scores
            pool = problems[prob_idx]['pool']
            update_candidate_scores(
                pool.candidates,
                scored_candidates,
                iteration,
                pool._normalize_sql,
                gamma,
                consistency_weight,
            )

            # Update experience scores
            for score_info in parsed.get('experience_scores', []):
                exp_id = score_info.get('id', 0) - 1
                if 0 <= exp_id < len(experience):
                    experience[exp_id]['score'] = score_info.get('usefulness', 5)

        elif meta['type'] == 'decide':
            # Process decide response
            parsed = parse_decide_response(response, num_groups, max_auxiliary)
            strategies[prob_idx] = parsed

    return total_scored, strategies
