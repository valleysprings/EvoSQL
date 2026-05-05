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
from utils.parser.args import get_nested, load_yaml_config

from prompt.critic import (
    SCORE_AND_TARGET_TEMPLATE_NO_GT,
    SCORE_AND_TARGET_TEMPLATE_WITH_GT,
    GROUP_SCORE_AND_TARGET_TEMPLATE_NO_GT_1_SCORE,
    GROUP_SCORE_AND_TARGET_TEMPLATE_NO_GT_4_SCORE,
    PAIRWISE_REWARD_CANDIDATE_TEMPLATE,
    MUTATION_TARGETS,
    MUTATION_INSTRUCTIONS,
)
from prompt.generator import GENERATION_INSTRUCTIONS


# ==============================================================================
# Parse Failure Helpers
# ==============================================================================

def _parsed_ok(parsed: Dict[str, Any]) -> bool:
    """Return whether a critic parse produced usable scores."""
    return bool(parsed.get('parsed', False))


def _first_output_text(output: Any) -> Optional[str]:
    completions = getattr(output, 'outputs', None)
    if not completions:
        return None
    return getattr(completions[0], 'text', '')


def _group_bundle_needs_retry(parsed_bundle: Dict[str, Any], expected_count: int) -> bool:
    """Retry the whole problem if any candidate evaluation failed to parse."""
    parsed_map = parsed_bundle.get('evaluations', {})
    return any(not _parsed_ok(parsed_map.get(i, {})) for i in range(1, expected_count + 1))


def _parsed_score_dict(parsed: Dict[str, Any]) -> Dict[str, float]:
    """Return the actual score rubrics emitted by the critic."""
    scores = parsed.get('scores')
    if isinstance(scores, dict) and scores:
        return {str(k): float(v) for k, v in scores.items()}

    score_fields = parsed.get('score_fields')
    if isinstance(score_fields, list):
        result = {}
        for field in score_fields:
            if field in parsed:
                result[str(field)] = float(parsed[field])
        if result:
            return result

    if 'score' in parsed:
        return {'score': float(parsed['score'])}

    return {}


def _get_parse_retry_attempts() -> int:
    """Read critic parse retry count from evolve_config.yaml."""
    attempts = get_nested(load_yaml_config(), 'critic', 'parse_retry_attempts', default=1)
    return max(0, int(attempts))


def _get_execution_hard_cap(status: str) -> float:
    """Read execution hard-cap score for a status from evolve_config.yaml."""
    defaults = {'error': -1.0, 'timeout': 0.0, 'valid_empty': 0.0}
    return float(get_nested(
        load_yaml_config(),
        'critic', 'execution_hard_caps', status,
        default=defaults.get(status, 0.0),
    ))


def _execution_assessment_from_exec_info(exec_info: Dict[str, Any]) -> str:
    """Map executor metadata to the critic execution assessment labels."""
    if not exec_info:
        return 'error'
    if exec_info.get('timeout', False):
        return 'timeout'
    if exec_info.get('error_msg') or not exec_info.get('syntax_valid', False):
        return 'error'
    if not exec_info.get('has_result', False):
        return 'valid_empty'
    return 'valid_nonempty'


def _repair_issue_for_execution(status: str, exec_info: Dict[str, Any]) -> str:
    """Create repair-oriented feedback for execution failures."""
    if status == 'error':
        error_msg = str((exec_info or {}).get('error_msg') or 'invalid SQL')[:160]
        return (
            f"problem: execution error ({error_msg}); "
            "fix: correct the SQLite syntax/schema references, aliases, and literals, then regenerate an executable query"
        )
    if status == 'timeout':
        return (
            "problem: execution timeout; "
            "fix: simplify joins/aggregation, add selective predicates or LIMIT when semantically required, and avoid Cartesian joins"
        )
    if status == 'valid_empty':
        return (
            "problem: query executed but returned no rows; "
            "fix: verify entity/filter literals, join keys, and grouping granularity against schema comments/example values"
        )
    return ""


def _ensure_issue_has_fix(issue: str, repair_issue: str) -> str:
    """Ensure invalid candidates carry actionable repair feedback."""
    normalized = (issue or '').strip()
    if not normalized or normalized.lower() == 'none':
        return repair_issue
    lowered = normalized.lower()
    if 'fix:' in lowered or 'repair' in lowered:
        return normalized
    repair = repair_issue.split('fix:', 1)[-1].strip()
    return f"{normalized}; fix: {repair}"


def _apply_execution_hard_cap(parsed: Dict[str, Any], exec_info: Dict[str, Any]) -> Dict[str, Any]:
    """Force configured scores for non-success execution while preserving parse failures."""
    if not _parsed_ok(parsed):
        return parsed
    status = _execution_assessment_from_exec_info(exec_info)
    if status not in {'error', 'timeout', 'valid_empty'}:
        return parsed

    capped = dict(parsed)
    score = _get_execution_hard_cap(status)
    score_fields = list(_parsed_score_dict(capped).keys()) or ['score']
    for field in score_fields:
        capped[field] = score
    capped['scores'] = {field: score for field in score_fields}
    capped['score_fields'] = score_fields
    capped['confidence'] = score
    capped['issues'] = _ensure_issue_has_fix(
        str(capped.get('issues', '')),
        _repair_issue_for_execution(status, exec_info),
    )
    return capped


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
    prompt_name: Optional[str] = None,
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
        exec_status = get_exec_status_string(cand.exec_info, include_preview=True)
        parts.append(
            f"""### Candidate {idx}
SQL:
```sql
{cand.sql}
```
Precomputed execution evidence: {exec_status}
"""
        )

    if prompt_name is None:
        prompt_name = get_nested(
            load_yaml_config(),
            'co_evolve',
            'group_critic_prompt',
            default='1_score',
        )
    prompt_name = str(prompt_name).strip().lower()
    if prompt_name in {'1', '1_score', 'one_score', 'single', 'single_score'}:
        template = GROUP_SCORE_AND_TARGET_TEMPLATE_NO_GT_1_SCORE
    elif prompt_name in {'4', '4_score', 'four_score', 'multi', 'multi_score'}:
        template = GROUP_SCORE_AND_TARGET_TEMPLATE_NO_GT_4_SCORE
    else:
        raise ValueError(
            "Unknown co_evolve.group_critic_prompt: "
            f"{prompt_name}. Expected 1_score or 4_score."
        )

    return template.format(
        question=clean_question,
        prior_cumulative_summary=prior_cumulative_summary or "None yet.",
        candidates_block="\n".join(parts).strip(),
        targets_list=targets_list,
        execution_error_score=_get_execution_hard_cap('error'),
        execution_timeout_score=_get_execution_hard_cap('timeout'),
        execution_valid_empty_score=_get_execution_hard_cap('valid_empty'),
    )


# ==============================================================================
# Reward Model Reranker
# ==============================================================================


def pairwise_reward_candidate_prompt(question: str, cand) -> str:
    clean_question = question
    suffix = "\n\n" + GENERATION_INSTRUCTIONS
    if clean_question.endswith(suffix):
        clean_question = clean_question[:-len(suffix)].rstrip()

    return PAIRWISE_REWARD_CANDIDATE_TEMPLATE.format(
        question=clean_question,
        sql=cand.sql,
        exec_info=get_exec_status_string(cand.exec_info, include_preview=True),
    )


def _messages_to_reward_text(reward_judge_llm, messages) -> str:
    if isinstance(messages, str):
        return messages

    try:
        tokenizer = reward_judge_llm.get_tokenizer()
    except Exception:
        tokenizer = None

    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
        except Exception:
            pass

    if isinstance(messages, list):
        parts = []
        for message in messages:
            if isinstance(message, dict):
                role = message.get("role", "user")
                content = message.get("content", "")
                parts.append(f"{role}: {content}")
            else:
                parts.append(str(message))
        return "\n\n".join(parts)

    return str(messages)


def _extract_pooling_score(output) -> float:
    outputs = getattr(output, "outputs", output)

    if hasattr(outputs, "score"):
        return float(outputs.score)

    if hasattr(outputs, "probs"):
        probs = outputs.probs
        if not probs:
            return 0.0
        return float(probs[-1])

    data = getattr(outputs, "data", None)
    if data is not None:
        try:
            return float(data.squeeze().item())
        except Exception:
            pass

    if isinstance(outputs, (int, float)):
        return float(outputs)

    raise ValueError(f"Unsupported reward model output type: {type(output).__name__}")


def execute_pairwise_reward_scores(
    reward_judge_llm,
    prompts: List[str],
    time_logger=None,
    logger=None,
):
    supported_tasks = set(getattr(reward_judge_llm, "supported_tasks", []) or [])
    if logger:
        logger.detail(
            "Reward model vLLM tasks: "
            f"{sorted(supported_tasks) if supported_tasks else 'unknown'}"
        )

    if time_logger:
        time_logger.start("pairwise_reward_judge")
    try:
        if "score" not in supported_tasks:
            raise ValueError(
                "Reward model must expose vLLM supported task 'score' "
                f"for encode(..., pooling_task='score'); got {sorted(supported_tasks)}"
            )
        if not hasattr(reward_judge_llm, "encode"):
            raise ValueError("Reward model LLM object must provide vLLM encode API")
        outputs = reward_judge_llm.encode(prompts, pooling_task="score")
        api_name = "encode_score"
    finally:
        if time_logger:
            time_logger.stop("pairwise_reward_judge", {"num_prompts": len(prompts)})

    if logger:
        logger.detail(f"Reward model vLLM API used: {api_name}")

    return [_extract_pooling_score(output) for output in outputs]


def apply_pairwise_reward_judge(
    problems,
    render_prompt_fn,
    reward_judge_llm,
    temperature: float = 0.0,
    max_tokens: int = 32,
    logger=None,
    time_logger=None,
    llm_logger=None,
    iteration: int = 0,
    add_consistency_bonus: bool = False,
    consistency_weight: float = 0.0,
) -> int:
    """Use a separate reward model to set valid-candidate utilities."""
    prompts = []
    candidate_refs = []  # (problem_idx, valid_i)
    valid_lists = []

    for prob_idx, problem in enumerate(problems):
        pool = getattr(problem, "pool", None)
        valid = [cand for cand in pool.candidates if cand.valid] if pool else []
        valid_lists.append(valid)

        if pool:
            for cand in pool.candidates:
                if not cand.valid:
                    cand.reward_score = None
                    cand.pairwise_score = None
                    cand.pairwise_utility = None
                    cand.utility = -1.0

        for i, cand in enumerate(valid):
            prompt = pairwise_reward_candidate_prompt(problem.prompt, cand)
            rendered = render_prompt_fn(prompt, phase="critic")
            prompts.append(_messages_to_reward_text(reward_judge_llm, rendered))
            candidate_refs.append((prob_idx, i))

    if not prompts:
        for valid in valid_lists:
            if len(valid) == 1:
                valid[0].reward_score = 1.0
                valid[0].pairwise_score = 1.0
                valid[0].pairwise_utility = 1.0
                valid[0].utility = 1.0
        return sum(len(v) for v in valid_lists)

    if logger:
        logger.detail(f"Reward model: scoring {len(prompts)} valid candidates")

    if llm_logger:
        llm_logger.log(
            phase="reward_model_score_request",
            iteration=iteration,
            prompts=prompts,
            responses=[[] for _ in prompts],
            problem_indices=[prob_idx for prob_idx, _i in candidate_refs],
            sampling_params={"api": "pooling_score", "temperature": temperature, "max_tokens": max_tokens},
            extra={"status": "submitted"},
        )

    scores = execute_pairwise_reward_scores(
        reward_judge_llm,
        prompts,
        time_logger=time_logger,
        logger=logger,
    )

    if llm_logger:
        llm_logger.log(
            phase="reward_model_score",
            iteration=iteration,
            prompts=prompts,
            responses=[[str(score)] for score in scores],
            problem_indices=[prob_idx for prob_idx, _i in candidate_refs],
            sampling_params={"api": "pooling_score", "temperature": temperature, "max_tokens": max_tokens},
        )

    score_lists = [[0.0] * len(valid) for valid in valid_lists]
    for score, (prob_idx, i) in zip(scores, candidate_refs):
        score_lists[prob_idx][i] = score
        valid_lists[prob_idx][i].reward_score = score

    total_valid = 0
    for valid, raw_scores in zip(valid_lists, score_lists):
        n_valid = len(valid)
        total_valid += n_valid
        if n_valid == 0:
            continue
        if n_valid == 1:
            if valid[0].reward_score is None:
                valid[0].reward_score = raw_scores[0]
            valid[0].pairwise_score = 1.0
            valid[0].pairwise_utility = 1.0
            valid[0].utility = 1.0
            continue

        min_score = min(raw_scores)
        max_score = max(raw_scores)
        if max_score > min_score:
            utilities = [(score - min_score) / (max_score - min_score) for score in raw_scores]
        else:
            utilities = [0.5] * n_valid

        for cand, raw_score, utility in zip(valid, raw_scores, utilities):
            cand.reward_score = raw_score
            cand.pairwise_score = utility
            cand.pairwise_utility = utility
            cand.utility = utility
            if add_consistency_bonus:
                cand.utility += consistency_weight * float(cand.consistency_bonus or 0.0)

    return total_valid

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
    group_critic_prompt_name: Optional[str] = None,
    pairwise_reward_llm = None,
    pairwise_reward_temperature: float = 0.0,
    pairwise_reward_max_tokens: int = 32,
    pairwise_reward_add_consistency_bonus: bool = False,
    pairwise_reward_consistency_weight: float = 0.0,
    skip_llm_scoring: bool = False,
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

            if skip_llm_scoring:
                cand.score_count = 1
                cand.raw_score = 0.0
                cand.verifier_scores = cand.verifier_scores or {}
                continue

            if not use_group_critic:
                # Build prompt for critic
                exec_status = get_exec_status_string(exec_info, include_preview=True)
                prompt = critic_prompt(
                    question=problem.prompt,
                    sql=sql,
                    exec_status=exec_status,
                    gold_sql=problem.gold_sql if use_gold_answer_for_teacher else None,
                )
                all_prompts.append(render_prompt_fn(prompt, phase="critic"))
                prompt_to_idx.append((prob_idx, cand_idx))

        if use_group_critic and not skip_llm_scoring:
            scored_candidate_indices = [i for i, cand in enumerate(unscored) if cand.sql]
            if scored_candidate_indices:
                group_candidates = [unscored[i] for i in scored_candidate_indices]
                prompt = critic_group_prompt(
                    question=problem.prompt,
                    candidates=group_candidates,
                    prior_cumulative_summary=getattr(problem, 'cumulative_summary', '') or '',
                    prompt_name=group_critic_prompt_name,
                )
                grouped_prompts.append((prob_idx, scored_candidate_indices, render_prompt_fn(prompt, phase="critic")))

    total_unscored = len(grouped_prompts) if use_group_critic else len(all_prompts)

    if n_invalid_scored_zero > 0 and logger:
        logger.detail(f"Scored {n_invalid_scored_zero} invalid candidates as 0 (syntax error/empty/timeout)")

    # === vLLM scoring (only if there are unscored candidates) ===
    if skip_llm_scoring:
        if logger:
            logger.detail("Skipping LLM critic scores; pairwise reward reranker will set utilities")
    elif total_unscored > 0:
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
            parsed_group_results = []
            for output, (_prob_idx, cand_indices, _prompt) in zip(outputs, grouped_prompts):
                response = _first_output_text(output)
                if response is None:
                    parsed_group_results.append((None, None))
                else:
                    parsed_bundle = parse_group_score_and_target(response, expected_count=len(cand_indices))
                    parsed_group_results.append((response, parsed_bundle))

            parse_retry_attempts = _get_parse_retry_attempts()
            for retry_attempt in range(parse_retry_attempts):
                retry_indices = [
                    idx for idx, (_response, parsed_bundle) in enumerate(parsed_group_results)
                    if parsed_bundle is not None
                    and _group_bundle_needs_retry(parsed_bundle, expected_count=len(grouped_prompts[idx][1]))
                ]
                if not retry_indices:
                    break
                if logger:
                    logger.detail(
                        f"Retrying {len(retry_indices)} group critic calls with parse errors "
                        f"(attempt {retry_attempt + 1}/{parse_retry_attempts})..."
                    )
                retry_prompts = [prompts[i] for i in retry_indices]
                retry_problem_indices = [problem_indices[i] for i in retry_indices]
                retry_outputs = execute_with_critic_config(
                    critic_llm, retry_prompts, verifier_temperature, verifier_max_tokens,
                    time_logger=time_logger, phase='llm_scoring_retry'
                )
                if llm_logger:
                    llm_logger.log(
                        phase="critic_retry",
                        iteration=iteration,
                        prompts=retry_prompts,
                        outputs=retry_outputs,
                        problem_indices=retry_problem_indices,
                        sampling_params={'n': 1, 'temperature': verifier_temperature, 'max_tokens': verifier_max_tokens},
                        extra={'group_critic': use_group_critic, 'retry': True},
                    )
                for retry_idx, output in zip(retry_indices, retry_outputs):
                    _prob_idx, cand_indices, _prompt = grouped_prompts[retry_idx]
                    response = _first_output_text(output)
                    if response is None:
                        parsed_group_results[retry_idx] = (None, None)
                    else:
                        parsed_bundle = parse_group_score_and_target(response, expected_count=len(cand_indices))
                        parsed_group_results[retry_idx] = (response, parsed_bundle)

            skipped_group_candidates = 0
            for (response, parsed_bundle), (prob_idx, cand_indices, _prompt) in zip(parsed_group_results, grouped_prompts):
                if parsed_bundle is None:
                    skipped_group_candidates += len(cand_indices)
                    continue
                parsed_map = parsed_bundle.get('evaluations', {})
                problem = problems[prob_idx]
                cumulative_summary = parsed_bundle.get('cumulative_summary', '').strip()
                if cumulative_summary:
                    problem.cumulative_summary = cumulative_summary
                for local_idx, cand_idx in enumerate(cand_indices, 1):
                    parsed = parsed_map.get(local_idx, parse_score_and_target(""))
                    cand = unscored_lists[prob_idx][cand_idx]
                    invalid_reason = invalid_reasons.get((prob_idx, cand_idx))
                    parsed = _apply_execution_hard_cap(parsed, cand.exec_info)

                    cand.raw_score = parsed.get('confidence', 0.0) or 0.0
                    cand.verifier_scores = _parsed_score_dict(parsed)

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
            if skipped_group_candidates and logger:
                logger.detail(
                    f"Skipped {skipped_group_candidates} candidate critic evaluations after OpenAI timeouts"
                )
        else:
            parsed_results = []
            for output in outputs:
                response = _first_output_text(output)
                if response is None:
                    parsed_results.append((None, None))
                else:
                    parsed = parse_score_and_target(response)
                    parsed_results.append((response, parsed))

            parse_retry_attempts = _get_parse_retry_attempts()
            for retry_attempt in range(parse_retry_attempts):
                retry_indices = [
                    idx for idx, (_response, parsed) in enumerate(parsed_results)
                    if parsed is not None and not _parsed_ok(parsed)
                ]
                if not retry_indices:
                    break
                if logger:
                    logger.detail(
                        f"Retrying {len(retry_indices)} critic calls with parse errors "
                        f"(attempt {retry_attempt + 1}/{parse_retry_attempts})..."
                    )
                retry_prompts = [prompts[i] for i in retry_indices]
                retry_problem_indices = [problem_indices[i] for i in retry_indices]
                retry_outputs = execute_with_critic_config(
                    critic_llm, retry_prompts, verifier_temperature, verifier_max_tokens,
                    time_logger=time_logger, phase='llm_scoring_retry'
                )
                if llm_logger:
                    llm_logger.log(
                        phase="critic_retry",
                        iteration=iteration,
                        prompts=retry_prompts,
                        outputs=retry_outputs,
                        problem_indices=retry_problem_indices,
                        sampling_params={'n': 1, 'temperature': verifier_temperature, 'max_tokens': verifier_max_tokens},
                        extra={'group_critic': use_group_critic, 'retry': True},
                )
                for retry_idx, output in zip(retry_indices, retry_outputs):
                    response = _first_output_text(output)
                    if response is None:
                        parsed_results[retry_idx] = (None, None)
                    else:
                        parsed = parse_score_and_target(response)
                        parsed_results[retry_idx] = (response, parsed)

            # Parse and assign scores + targets
            skipped_critic_candidates = 0
            for (response, parsed), (prob_idx, cand_idx) in zip(parsed_results, prompt_to_idx):
                if parsed is None:
                    skipped_critic_candidates += 1
                    continue

                cand = unscored_lists[prob_idx][cand_idx]
                invalid_reason = invalid_reasons.get((prob_idx, cand_idx))
                parsed = _apply_execution_hard_cap(parsed, cand.exec_info)

                # Store raw LLM score — dynamic scores computed in score.py
                cand.raw_score = parsed.get('confidence', 0.0) or 0.0
                cand.verifier_scores = _parsed_score_dict(parsed)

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
            if skipped_critic_candidates and logger:
                logger.detail(
                    f"Skipped {skipped_critic_candidates} critic evaluations after OpenAI timeouts"
                )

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

    if pairwise_reward_llm is not None:
        if logger:
            logger.detail("Applying reward-model utilities over valid candidates...")
        total_pairwise_valid = apply_pairwise_reward_judge(
            problems=problems,
            render_prompt_fn=render_prompt_fn,
            reward_judge_llm=pairwise_reward_llm,
            temperature=pairwise_reward_temperature,
            max_tokens=pairwise_reward_max_tokens,
            logger=logger,
            time_logger=time_logger,
            llm_logger=llm_logger,
            iteration=iteration,
            add_consistency_bonus=pairwise_reward_add_consistency_bonus,
            consistency_weight=pairwise_reward_consistency_weight,
        )
        if logger:
            logger.detail(f"Reward model reranked {total_pairwise_valid} valid candidates")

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
