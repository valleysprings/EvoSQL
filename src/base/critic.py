"""
Critic Operator - LLM-based scoring and target selection.

Handles:
- Scoring: Score all candidates via LLM critic (rubrics-based)
- Target Selection: Select mutation targets for next round

No SQL execution - all execution handled by execute_to_pool.
Router functions are in memory/router.py.
"""

from typing import List, Dict, Any, Optional

from utils.parser.llm import (
    parse_score_and_target,
    get_exec_status_string,
)

from prompt.critic import (
    SCORE_AND_TARGET_TEMPLATE_NO_GT,
    SCORE_AND_TARGET_TEMPLATE_WITH_GT,
    MUTATION_TARGETS,
    MUTATION_INSTRUCTIONS,
)
from prompt.inference import GENERATION_INSTRUCTIONS


# ==============================================================================
# Prompt Building Functions
# ==============================================================================

def critic_prompt(
    question: str,
    sql: str,
    exec_status: str = "Not executed",
    available_targets: list = None,
    gold_sql: Optional[str] = None,
) -> str:
    """
    Build combined prompt for scoring AND target selection (one vLLM call).

    Args:
        question: Original problem with schema (may contain generation instructions to strip)
        sql: SQL query to evaluate
        exec_status: Execution status
        available_targets: List of mutation targets

    Returns:
        Formatted user message string (no system prompt content)
    """
    if available_targets is None:
        available_targets = MUTATION_TARGETS

    # Strip generation instructions from question (not relevant for evaluation)
    clean_question = question
    suffix = "\n\n" + GENERATION_INSTRUCTIONS
    if clean_question.endswith(suffix):
        clean_question = clean_question[:-len(suffix)].rstrip()

    targets_list = "\n".join([f"- {t}: {MUTATION_INSTRUCTIONS.get(t, '')}" for t in available_targets])
    if gold_sql:
        return SCORE_AND_TARGET_TEMPLATE_WITH_GT.format(
            question=clean_question,
            sql=sql,
            exec_status=exec_status,
            targets_list=targets_list,
            gold_sql=gold_sql,
        )

    return SCORE_AND_TARGET_TEMPLATE_NO_GT.format(
        question=clean_question,
        sql=sql,
        exec_status=exec_status,
        targets_list=targets_list,
    )

# =============================================================================
# Main Critic Operators
# =============================================================================

def critic(
    problems,
    # Prompt rendering
    render_prompt_fn,
    # vLLM
    critic_llm,
    verifier_temperature: float = 0.1,
    verifier_max_tokens: int = 1024,
    # Score computation
    gamma: float = 0.9,
    consistency_weight: float = 0.5,
    ucb_kappa: float = 1.0,
    conf_threshold: float = 5.0,
    # Logging
    logger = None,
    time_logger = None,
    critic_logger = None,
    llm_logger = None,
    iteration: int = 0,
    use_gold_answer_for_teacher: bool = False,
) -> int:
    """
    Score ALL candidates and select mutation targets.

    One vLLM call per candidate that:
    1. Assigns confidence score (0-10) via rubrics
    2. Selects mutation target for next round

    Args:
        problems: List of problem dicts
        render_prompt_fn: Function to render prompt with chat template
        critic_llm: vLLM model for scoring
        verifier_temperature: Temperature for verifier
        verifier_max_tokens: Max tokens for verifier response
        gamma: Decay factor for temporal score
        consistency_weight: λ_cons for Eq. 7
        ucb_kappa: κ exploration coefficient for Eq. 9
        conf_threshold: s0 min confidence for consistency count (Eq. 8)
        logger: Main logger
        time_logger: Time tracking logger
        llm_logger: LLM I/O logger
        critic_logger: Critic score logger

    Returns:
        Total number of candidates scored
    """
    # Collect ALL unscored candidates
    all_prompts = []
    prompt_to_idx = []  # (prob_idx, cand_idx_in_unscored_list)
    unscored_lists = []
    n_invalid_scored_zero = 0
    invalid_reasons = {}  # Track invalid reasons locally: (prob_idx, cand_idx) -> reason

    for prob_idx, problem in enumerate(problems):
        # Still score unscored candidates even for early_stopped problems
        # Early stop only prevents new generation, not scoring of existing candidates
        unscored = problem.pool.get_all_unscored()
        if problem.early_stop and not unscored:
            unscored_lists.append([])
            continue
        unscored_lists.append(unscored)

        for cand_idx, cand in enumerate(unscored):
            sql = cand.sql
            exec_info = cand.exec_info

            if not sql:
                continue

            # Check if invalid (syntax error / empty result / timeout)
            is_syntax_error = not exec_info.get('syntax_valid', False)
            is_empty_result = exec_info.get('syntax_valid', False) and not exec_info.get('has_result', False)
            is_timeout = exec_info.get('timeout', False)
            is_invalid = is_syntax_error or is_empty_result or is_timeout

            if is_invalid:
                if is_syntax_error:
                    invalid_reasons[(prob_idx, cand_idx)] = 'syntax_error'
                elif is_timeout:
                    invalid_reasons[(prob_idx, cand_idx)] = 'timeout'
                else:
                    invalid_reasons[(prob_idx, cand_idx)] = 'empty_result'
                n_invalid_scored_zero += 1

            # Build prompt for critic
            exec_status = get_exec_status_string(exec_info)
            prompt = critic_prompt(
                question=problem.prompt,
                sql=sql,
                exec_status=exec_status,
                gold_sql=problem.gold_sql if use_gold_answer_for_teacher else None,
            )
            all_prompts.append(render_prompt_fn(prompt, phase="critic"))
            prompt_to_idx.append((prob_idx, cand_idx))

    total_unscored = len(all_prompts)

    if n_invalid_scored_zero > 0 and logger:
        logger.detail(f"Scored {n_invalid_scored_zero} invalid candidates as 0 (syntax error/empty/timeout)")

    # === vLLM scoring (only if there are unscored candidates) ===
    if total_unscored > 0:
        if logger:
            logger.detail(f"Scoring {total_unscored} candidates via critic...")

        from base.llm_exec import execute_with_critic_config
        outputs = execute_with_critic_config(
            critic_llm, all_prompts, verifier_temperature, verifier_max_tokens,
            time_logger=time_logger, phase='vllm_scoring'
        )

        # Log LLM call
        if llm_logger:
            all_responses = [[o.text for o in out.outputs] for out in outputs]
            critic_prob_indices = [pi for pi, _ci in prompt_to_idx]
            llm_logger.log(
                phase="critic",
                iteration=iteration,
                prompts=all_prompts,
                responses=all_responses,
                problem_indices=critic_prob_indices,
                sampling_params={'n': 1, 'temperature': verifier_temperature, 'max_tokens': verifier_max_tokens},
            )

        # Parse and assign scores + targets
        for output, (prob_idx, cand_idx) in zip(outputs, prompt_to_idx):
            response = output.outputs[0].text
            parsed = parse_score_and_target(response)

            cand = unscored_lists[prob_idx][cand_idx]
            invalid_reason = invalid_reasons.get((prob_idx, cand_idx))

            # Store raw LLM score — dynamic scores computed in score.py
            cand.raw_score = parsed.get('confidence', 0.0) or 0.0
            cand.verifier_scores = {
                'alignment': parsed.get('alignment', 0),
                'schema': parsed.get('schema', 0),
                'logic': parsed.get('logic', 0),
                'completeness': parsed.get('completeness', 0),
            }

            if invalid_reason:
                cand.next_target = parsed.get('target') or 'GENERAL'
            elif parsed.get('target') is None:
                cand.next_target = 'GENERAL'
            else:
                cand.next_target = parsed['target']

            cand.targets = parsed.get('targets', [])
            cand.issues = parsed.get('issues', '')
            cand.reasoning = parsed.get('reasoning', '')
            cand.discrepancy_summary = parsed.get('discrepancy_summary', '')
            cand.root_causes = parsed.get('root_causes', [])
            cand.requirement_checklist = parsed.get('requirement_checklist', [])
            cand.matches_reference_semantics = parsed.get('matches_reference_semantics')
            cand.used_reference_signal = parsed.get('used_reference_signal')
            cand.verifier_raw_response = response

    else:
        if logger:
            logger.detail("No new unscored candidates, recomputing temporal UCB only")

    # === Always recompute UCB scores (Eq. 5→6→7→8→9) ===
    # Utility (Eq. 7) has γ^(t-t(c)) temporal decay, so ALL candidates
    # need UCB recomputation every round as current_iter advances.
    for problem, scored in zip(problems, unscored_lists):
        problem.pool.update_scores(
            scored,
            gamma=gamma,
            consistency_weight=consistency_weight,
            ucb_kappa=ucb_kappa,
            conf_threshold=conf_threshold,
        )

    # Log critic scores AFTER update_scores so confidence/utility/ucb are populated
    if critic_logger:
        for prob_idx, (problem, scored) in enumerate(zip(problems, unscored_lists)):
            if scored:
                critic_logger.log_scores(
                    problem_idx=prob_idx,
                    candidates=scored,
                    iteration=iteration,
                    phase="scoring",
                    db_id=problem.db_id,
                    question=problem.question or problem.prompt,
                )

    # Log statistics
    if logger and critic_logger:
        critic_logger.log_scoring_stats(problems, unscored_lists, logger)
    elif logger:
        total_valid = sum(p.pool.valid_size for p in problems if p.pool is not None)
        logger.detail(f"Scored {total_unscored} candidates, {total_valid} valid in pools")

    return total_unscored
