"""
Critic Operator - LLM-based scoring and target selection.

Handles:
- Scoring ALL candidates via LLM critic (rubrics-based)
- Selecting mutation targets for next round
- Optional verification SQL execution
"""

from collections import defaultdict
from typing import List, Dict, Any, Optional, Callable


def critic(
    problems: List[Dict],
    # Prompt building
    build_score_prompt_fn: Callable,
    render_prompt_fn: Callable,
    get_status_string_fn: Callable,
    # vLLM
    critic_llm,
    verifier_temperature: float = 0.1,
    verifier_max_tokens: int = 1024,
    # Score computation
    gamma: float = 0.9,
    consistency_weight: float = 0.5,
    # Verification
    use_verification: bool = False,
    execute_batch_fn: Callable = None,
    # Logging
    logger = None,
    time_logger = None,
    vllm_logger = None,
    critic_logger = None,
) -> int:
    """
    Score ALL candidates and select mutation targets.

    One vLLM call per candidate that:
    1. Assigns confidence score (0-10) via rubrics
    2. Selects mutation target for next round

    Args:
        problems: List of problem dicts
        build_score_prompt_fn: Function to build score_and_target prompt
        render_prompt_fn: Function to render prompt with chat template
        get_status_string_fn: Function to get exec status string
        critic_llm: vLLM model for scoring
        verifier_temperature: Temperature for verifier
        verifier_max_tokens: Max tokens for verifier response
        gamma: Decay factor for temporal score
        consistency_weight: Bonus for result consistency
        use_verification: Whether to execute verification SQLs
        execute_batch_fn: Function for batch SQL execution
        logger: Main logger
        time_logger: Time tracking logger
        vllm_logger: vLLM call logger
        critic_logger: Critic score logger

    Returns:
        Total number of candidates scored
    """
    from vllm import SamplingParams
    from utils.parser.llm import parse_score_and_target

    # Collect ALL unscored candidates
    all_prompts = []
    prompt_to_idx = []  # (prob_idx, cand_idx_in_unscored_list)
    unscored_lists = []
    n_invalid_scored_zero = 0

    for prob_idx, problem in enumerate(problems):
        # Skip early_stopped problems
        if problem.get('early_stop', False):
            unscored_lists.append([])
            continue

        # Get all unscored candidates
        unscored = problem['pool'].get_all_unscored()
        unscored_lists.append(unscored)

        for cand_idx, cand in enumerate(unscored):
            sql = cand.get('sql', '')
            exec_info = cand.get('exec_info', {})

            if not sql:
                continue

            # Check if invalid (syntax error / empty result / timeout)
            is_syntax_error = not exec_info.get('syntax_valid', False)
            is_empty_result = exec_info.get('syntax_valid', False) and not exec_info.get('has_result', False)
            is_timeout = exec_info.get('timeout', False)
            is_invalid = is_syntax_error or is_empty_result or is_timeout

            if is_invalid:
                if is_syntax_error:
                    cand['_invalid_reason'] = 'syntax_error'
                elif is_timeout:
                    cand['_invalid_reason'] = 'timeout'
                else:
                    cand['_invalid_reason'] = 'empty_result'
                n_invalid_scored_zero += 1

            # Build prompt for critic
            exec_status = get_status_string_fn(exec_info)
            prompt = build_score_prompt_fn(
                question=problem['orig_prompt'],
                sql=sql,
                exec_status=exec_status
            )
            all_prompts.append(render_prompt_fn(prompt, phase="critic"))
            prompt_to_idx.append((prob_idx, cand_idx))

    total_unscored = len(all_prompts)
    if total_unscored == 0 and n_invalid_scored_zero == 0:
        if logger:
            logger.detail("No unscored candidates to process")
        return 0

    if n_invalid_scored_zero > 0 and logger:
        logger.detail(f"Scored {n_invalid_scored_zero} invalid candidates as 0 (syntax error/empty/timeout)")

    if total_unscored == 0:
        if logger:
            logger.detail("No valid candidates to send to critic")
        return n_invalid_scored_zero

    if logger:
        logger.detail(f"Scoring {total_unscored} valid candidates via critic...")

    # Single batch vLLM call
    sampling_params = SamplingParams(
        n=1,
        temperature=verifier_temperature,
        max_tokens=verifier_max_tokens
    )

    if time_logger:
        time_logger.start('vllm_scoring')
    outputs = critic_llm.generate(all_prompts, sampling_params)
    if time_logger:
        time_logger.stop('vllm_scoring', {'num_prompts': len(all_prompts)})

    # Log vLLM call
    if vllm_logger:
        all_responses = [[o.text for o in out.outputs] for out in outputs]
        vllm_logger.log_call(
            phase="scoring",
            prompts=all_prompts,
            responses=all_responses,
            sampling_params={'n': 1, 'temperature': verifier_temperature, 'max_tokens': verifier_max_tokens},
            iteration=0
        )

    # Parse and assign scores + targets
    verification_batch = []

    for output, (prob_idx, cand_idx) in zip(outputs, prompt_to_idx):
        response = output.outputs[0].text
        parsed = parse_score_and_target(response)

        cand = unscored_lists[prob_idx][cand_idx]
        problem = problems[prob_idx]

        invalid_reason = cand.get('_invalid_reason')

        if invalid_reason:
            # Invalid candidates: rule-based confidence = 0
            cand['confidence'] = 0
            cand['verifier_scores'] = {
                'syntax': 0 if invalid_reason == 'syntax_error' else 5,
                'schema': 0 if invalid_reason == 'empty_result' else 5,
                'logic': 0,
                'completeness': 0,
                'confidence': 0,
                invalid_reason: True,
            }
            cand['next_target'] = parsed['target'] if parsed['target'] else 'GENERAL'
        elif parsed['target'] is None:
            # Parse failed
            cand['confidence'] = 0
            cand['verifier_scores'] = {
                'syntax': 0, 'schema': 0, 'logic': 0, 'completeness': 0,
                'confidence': 0, 'parse_failed': True,
            }
            cand['next_target'] = 'GENERAL'
        else:
            # Valid candidate with successful parse
            cand['confidence'] = parsed['confidence']
            cand['verifier_scores'] = {
                'syntax': parsed['syntax'],
                'schema': parsed['schema'],
                'logic': parsed['logic'],
                'completeness': parsed['completeness'],
                'confidence': parsed['confidence'],
            }
            cand['next_target'] = parsed['target']

        cand['issues'] = parsed.get('issues', '')
        cand['reasoning'] = parsed.get('reasoning', '')
        cand['verifier_raw_response'] = response

        # Collect verification SQLs
        verification_sqls = parsed.get('verification_sqls', [])
        if verification_sqls and use_verification:
            db_path = problem.get('db_path')
            if db_path:
                cand['_pending_verifications'] = verification_sqls
                for v in verification_sqls:
                    verification_batch.append((prob_idx, cand_idx, db_path, v['sql'], v['purpose']))

    # Execute verification SQLs if needed
    if verification_batch and use_verification and execute_batch_fn:
        _execute_verifications(
            verification_batch, unscored_lists, problems,
            execute_batch_fn, logger, time_logger
        )

    # Update pools with scores
    for problem, scored in zip(problems, unscored_lists):
        problem['pool'].update_scores(
            scored,
            gamma=gamma,
            consistency_weight=consistency_weight
        )

    # Log critic scores
    if critic_logger:
        for prob_idx, (problem, scored) in enumerate(zip(problems, unscored_lists)):
            if scored:
                critic_logger.log_scores(
                    problem_idx=prob_idx,
                    candidates=scored,
                    iteration=0,
                    phase="scoring",
                    db_id=problem.get('db_id', ''),
                    question=problem.get('question', problem.get('orig_prompt', '')),
                )

    # Log statistics
    if logger:
        _log_scoring_stats(problems, unscored_lists, logger)

    return total_unscored


def _execute_verifications(
    verification_batch: List,
    unscored_lists: List[List[Dict]],
    problems: List[Dict],
    execute_batch_fn: Callable,
    logger,
    time_logger,
):
    """Execute verification SQLs in batch."""
    if logger:
        logger.detail(f"Executing {len(verification_batch)} verification SQLs...")

    if time_logger:
        time_logger.start('verification_exec')

    # Group by db_path
    db_groups = defaultdict(list)
    for prob_idx, cand_idx, db_path, sql, purpose in verification_batch:
        db_groups[db_path].append((prob_idx, cand_idx, sql, purpose))

    # Execute per database
    for db_path, items in db_groups.items():
        sqls = [item[2] for item in items]
        try:
            exec_results = execute_batch_fn(
                [(db_path, sqls)],
                timeout=5,
                num_workers=1
            )
            if exec_results and exec_results[0]:
                for (prob_idx, cand_idx, sql, purpose), exec_info in zip(items, exec_results[0]):
                    cand = unscored_lists[prob_idx][cand_idx]
                    for v in cand.get('_pending_verifications', []):
                        if v['sql'] == sql:
                            v['result'] = exec_info.get('result', [])
                            v['has_result'] = exec_info.get('has_result', False)
                            v['error'] = exec_info.get('error_msg', '')
                            break
        except Exception as e:
            if logger:
                logger.detail(f"Verification execution error: {e}")

    # Move pending to final
    for scored_list in unscored_lists:
        for cand in scored_list:
            if '_pending_verifications' in cand:
                cand['verifications'] = cand.pop('_pending_verifications')

    if time_logger:
        time_logger.stop('verification_exec', {'num_verifications': len(verification_batch)})


def _log_scoring_stats(problems: List[Dict], unscored_lists: List[List[Dict]], logger):
    """Log scoring statistics."""
    # Count invalid by category
    exec_error_count = 0
    empty_result_count = 0
    timeout_count = 0

    for problem in problems:
        for cand in problem['pool'].get_invalid():
            exec_info = cand.get('exec_info', {})
            if exec_info.get('timeout', False):
                timeout_count += 1
            elif exec_info.get('syntax_valid', False) and not exec_info.get('has_result', False):
                empty_result_count += 1
            else:
                exec_error_count += 1

    # Count targets and confidence
    target_counts = {}
    confidence_stats = {'scores': []}

    for scored_list in unscored_lists:
        for cand in scored_list:
            target = cand.get('next_target')
            if target is None:
                target = 'PARSE_FAILED'
            target_counts[target] = target_counts.get(target, 0) + 1

            if target != 'PARSE_FAILED':
                confidence_stats['scores'].append(cand.get('confidence', 0))

    # Log
    parse_failed_count = target_counts.pop('PARSE_FAILED', 0)
    none_count = target_counts.pop('NONE', 0)

    if target_counts:
        target_dist = ", ".join(f"{k}:{v}" for k, v in sorted(target_counts.items()))
        logger.detail(f"Mutation targets: {target_dist}")
    else:
        logger.detail("Mutation targets: (none)")

    if none_count > 0:
        logger.detail(f"Model says OK:    NONE:{none_count}")

    logger.detail(f"Errors (conf=0):  EXEC_ERROR:{exec_error_count}, EMPTY_RESULT:{empty_result_count}, TIMEOUT:{timeout_count}, PARSE_FAILED:{parse_failed_count}")

    if confidence_stats['scores']:
        scores = confidence_stats['scores']
        avg_conf = sum(scores) / len(scores)
        high_conf = sum(1 for s in scores if s >= 8)
        low_conf = sum(1 for s in scores if s < 5)
        logger.detail(f"Confidence stats: avg={avg_conf:.1f}, high(>=8):{high_conf}, low(<5):{low_conf}")
