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
    parse_group_score_and_target,
    get_exec_status_string,
)

from prompt.critic import (
    SCORE_AND_TARGET_TEMPLATE_NO_GT,
    SCORE_AND_TARGET_TEMPLATE_WITH_GT,
    GROUP_SCORE_AND_TARGET_TEMPLATE_NO_GT,
    MUTATION_TARGETS,
    MUTATION_INSTRUCTIONS,
)
from prompt.generator import GENERATION_INSTRUCTIONS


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


def critic_group_prompt(
    question: str,
    candidates: List[Dict[str, Any]],
    prior_cumulative_summary: str = "",
    available_targets: list = None,
) -> str:
    """Build one critic prompt for a whole candidate batch of a problem."""
    if available_targets is None:
        available_targets = MUTATION_TARGETS

    clean_question = question
    suffix = "\n\n" + GENERATION_INSTRUCTIONS
    if clean_question.endswith(suffix):
        clean_question = clean_question[:-len(suffix)].rstrip()

    targets_list = "\n".join([f"- {t}: {MUTATION_INSTRUCTIONS.get(t, '')}" for t in available_targets])

    parts = []
    for idx, cand in enumerate(candidates, 1):
        exec_status = get_exec_status_string(cand.exec_info)
        parts.append(
            f"""### Candidate {idx}
SQL:
```sql
{cand.sql}
```
Execution: {exec_status}
"""
        )

    return GROUP_SCORE_AND_TARGET_TEMPLATE_NO_GT.format(
        question=clean_question,
        prior_cumulative_summary=prior_cumulative_summary or "None yet.",
        candidates_block="\n".join(parts).strip(),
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
    consistency_weight: float = 1.0,
    tau: float = 5.0,
    # Logging
    logger = None,
    time_logger = None,
    critic_logger = None,
    llm_logger = None,
    iteration: int = 0,
    use_gold_answer_for_teacher: bool = False,
    use_group_critic: bool = False,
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
        tau: Min confidence for consistency count (Eq. 8)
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
    grouped_prompts = []  # (prob_idx, [cand_idx...], prompt)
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

            if not use_group_critic:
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

        if use_group_critic:
            scored_candidate_indices = [i for i, cand in enumerate(unscored) if cand.sql]
            if scored_candidate_indices:
                group_candidates = [unscored[i] for i in scored_candidate_indices]
                prompt = critic_group_prompt(
                    question=problem.prompt,
                    candidates=group_candidates,
                    prior_cumulative_summary=getattr(problem, 'cumulative_summary', '') or '',
                )
                grouped_prompts.append((prob_idx, scored_candidate_indices, render_prompt_fn(prompt, phase="critic")))

    total_unscored = len(grouped_prompts) if use_group_critic else len(all_prompts)

    if n_invalid_scored_zero > 0 and logger:
        logger.detail(f"Scored {n_invalid_scored_zero} invalid candidates as 0 (syntax error/empty/timeout)")

    # === vLLM scoring (only if there are unscored candidates) ===
    if total_unscored > 0:
        if logger:
            mode = "group critic" if use_group_critic else "critic"
            logger.detail(f"Scoring {total_unscored} {'problems' if use_group_critic else 'candidates'} via {mode}...")

        from base.llm_exec import execute_with_critic_config
        prompts = [p for _prob_idx, _cand_idxs, p in grouped_prompts] if use_group_critic else all_prompts
        problem_indices = [prob_idx for prob_idx, _cand_idxs, _p in grouped_prompts] if use_group_critic else [pi for pi, _ci in prompt_to_idx]
        outputs = execute_with_critic_config(
            critic_llm, prompts, verifier_temperature, verifier_max_tokens,
            time_logger=time_logger, phase='llm_scoring'
        )

        # Log LLM call
        if llm_logger:
            llm_logger.log(
                phase="critic",
                iteration=iteration,
                prompts=prompts,
                outputs=outputs,
                problem_indices=problem_indices,
                sampling_params={'n': 1, 'temperature': verifier_temperature, 'max_tokens': verifier_max_tokens},
                extra={'group_critic': use_group_critic},
            )

        if use_group_critic:
            for output, (prob_idx, cand_indices, _prompt) in zip(outputs, grouped_prompts):
                response = output.outputs[0].text
                parsed_bundle = parse_group_score_and_target(response, expected_count=len(cand_indices))
                parsed_map = parsed_bundle.get('evaluations', {})
                problem = problems[prob_idx]
                cumulative_summary = parsed_bundle.get('cumulative_summary', '').strip()
                if cumulative_summary:
                    problem.cumulative_summary = cumulative_summary
                for local_idx, cand_idx in enumerate(cand_indices, 1):
                    parsed = parsed_map.get(local_idx, parse_score_and_target(""))
                    cand = unscored_lists[prob_idx][cand_idx]
                    invalid_reason = invalid_reasons.get((prob_idx, cand_idx))

                    cand.raw_score = parsed.get('confidence', 0.0) or 0.0
                    cand.verifier_scores = {
                        'alignment': parsed.get('alignment', 0),
                        'schema': parsed.get('schema', 0),
                        'logic': parsed.get('logic', 0),
                        'completeness': parsed.get('completeness', 0),
                    }

                    cand.next_target = parsed.get('target')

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

                cand.next_target = parsed.get('target')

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
            logger.detail("No new unscored candidates, recomputing temporal utility only")

    # === Always recompute utility scores (Eq. 6→8→7) ===
    # Utility (Eq. 7) has γ^(t-t(c)) temporal decay, so ALL candidates
    # need utility recomputation every round as current_iter advances.
    for problem, scored in zip(problems, unscored_lists):
        problem.pool.update_scores(
            scored,
            gamma=gamma,
            consistency_weight=consistency_weight,
            tau=tau,
        )

    # Log critic scores AFTER update_scores so confidence/utility are populated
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
