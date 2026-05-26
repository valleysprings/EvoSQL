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
from utils.parser.args import (
    get_nested,
    load_yaml_config,
    require_config_bool,
    require_config_float,
    require_config_int,
)

from prompt.critic import (
    NO_REFERENCE_JUDGING_BLOCK,
    STRICT_OUTPUT_CHECKLIST_BLOCK,
    SCORE_AND_TARGET_TEMPLATE_WITH_GT,
    SCORE_AND_TARGET_TEMPLATE_NO_GT,
    SCORE_AND_TARGET_TEMPLATE_NO_GT_4_SCORE,
    GROUP_SCORE_AND_TARGET_TEMPLATE_NO_GT_1_SCORE,
    GROUP_SCORE_AND_TARGET_TEMPLATE_NO_GT_4_SCORE,
    PAIRWISE_REWARD_CANDIDATE_TEMPLATE,
    build_cluster_critic_prompt,
    build_best_of_n_critic_prompt,
)
from prompt.generator import GENERATION_INSTRUCTIONS


def _problem_log_idx(problem: Any, fallback_idx: int) -> int:
    """Return the stable dataset-level problem index for logs."""
    pool = getattr(problem, 'pool', None)
    meta = getattr(pool, 'problem_meta', {}) if pool is not None else {}
    value = meta.get('global_problem_idx', getattr(problem, 'global_problem_idx', fallback_idx))
    try:
        return int(value)
    except (TypeError, ValueError):
        return fallback_idx

def _propagate_cluster_scores(candidates: List[Dict[str, Any]], scored_reps: List[Dict[str, Any]]) -> None:
    """
    Propagate scores from cluster representatives to all cluster members.

    When in cluster mode, we only score one representative per cluster.
    This function copies the score from the representative to all other
    candidates with the same execution result.
    """
    from collections import defaultdict

    from memory.score import execution_cluster_key

    # Build map: execution outcome -> representative with score
    rep_scores = {}
    for rep in scored_reps:
        key = execution_cluster_key(rep)
        if key is not None and (getattr(rep, 'verifier_scores', None) or getattr(rep, 'raw_score', 0.0) > 0):
            rep_scores[key] = rep

    # Propagate scores to all candidates with matching execution outcome.
    for cand in candidates:
        key = execution_cluster_key(cand)
        if key is not None and key in rep_scores:
            rep = rep_scores[key]
            # Copy all score-related fields from representative
            cand.raw_score = rep.raw_score
            cand.verifier_scores = rep.verifier_scores
            cand.next_target = rep.next_target
            cand.targets = rep.targets
            cand.issues = rep.issues
            cand.reasoning = rep.reasoning
            cand.discrepancy_summary = rep.discrepancy_summary
            cand.root_causes = rep.root_causes
            cand.requirement_checklist = rep.requirement_checklist
            cand.matches_reference_semantics = rep.matches_reference_semantics
            cand.used_reference_signal = rep.used_reference_signal
            cand.verifier_raw_response = getattr(rep, 'verifier_raw_response', '')
            cand.score_count = 1
            cand.updated_iter = getattr(rep, 'updated_iter', getattr(rep, 'created_iter', 0))


def _cluster_representative_indices(candidates: List[Dict[str, Any]]) -> List[int]:
    """Return one candidate index per execution-result cluster, matching group prompt order."""
    from collections import defaultdict
    from memory.score import execution_cluster_key

    clusters = defaultdict(list)
    for idx, cand in enumerate(candidates):
        key = execution_cluster_key(cand)
        if key is not None:
            clusters[key].append((idx, cand))

    sorted_clusters = sorted(clusters.values(), key=len, reverse=True)
    rep_indices = []
    for cluster in sorted_clusters:
        rep_idx, _rep = max(cluster, key=lambda item: getattr(item[1], 'utility', 0.0))
        rep_indices.append(rep_idx)
    return rep_indices


def _score_execution_invalid_candidate(cand: Dict[str, Any]) -> None:
    """Assign configured hard-cap score to invalid candidates skipped by cluster critic."""
    status = _execution_assessment_from_exec_info(cand.exec_info)
    score = _get_execution_hard_cap(status)
    cand.raw_score = score
    cand.verifier_scores = {'score': score}
    cand.next_target = 'GENERAL'
    cand.targets = ['GENERAL']
    cand.issues = _repair_issue_for_execution(status, cand.exec_info)
    cand.reasoning = ''
    cand.verifier_raw_response = ''
    cand.score_count = 1


def _get_missing_critic_eval_score() -> float:
    """Score assigned when score-mode critic omits or fails to parse an evaluation."""
    return require_config_float(
        load_yaml_config(),
        'critic',
        'missing_eval_score',
        env_name='TTS2_CRITIC_MISSING_EVAL_SCORE',
    )


def _fallback_parsed_for_missing_critic_eval(cand) -> Dict[str, Any]:
    """Execution-status fallback when a group critic omits a candidate."""
    status = _execution_assessment_from_exec_info(getattr(cand, 'exec_info', {}) or {})
    score = _get_missing_critic_eval_score()
    return {
        'confidence': score,
        'scores': {'score': score},
        'score_fields': ['score'],
        'issues': f'missing critic evaluation; execution_status={status}',
        'reasoning': '',
        'target': 'GENERAL',
        'targets': ['GENERAL'],
        'requirement_checklist': [],
        'discrepancy_summary': '',
        'root_causes': [],
        'matches_reference_semantics': False,
        'used_reference_signal': False,
        'parsed': False,
    }


# =============================================================================
# Parse Failure Helpers
# =============================================================================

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


def _merge_group_retry_parse(
    previous_bundle: Dict[str, Any],
    retry_bundle: Dict[str, Any],
    expected_count: int,
) -> Dict[str, Any]:
    """Merge group critic retry results without discarding earlier parsed candidates."""
    if not previous_bundle:
        return retry_bundle
    if not retry_bundle:
        return previous_bundle

    previous_map = previous_bundle.get('evaluations', {}) or {}
    retry_map = retry_bundle.get('evaluations', {}) or {}
    merged_map = {}

    for i in range(1, expected_count + 1):
        retry_parsed = retry_map.get(i)
        previous_parsed = previous_map.get(i)
        if retry_parsed is not None and _parsed_ok(retry_parsed):
            merged_map[i] = retry_parsed
        elif previous_parsed is not None:
            merged_map[i] = previous_parsed
        elif retry_parsed is not None:
            merged_map[i] = retry_parsed

    for key, value in previous_map.items():
        merged_map.setdefault(key, value)
    for key, value in retry_map.items():
        if _parsed_ok(value):
            merged_map[key] = value
        else:
            merged_map.setdefault(key, value)

    retry_summary = (retry_bundle.get('cumulative_summary') or '').strip()
    previous_summary = (previous_bundle.get('cumulative_summary') or '').strip()
    return {
        'cumulative_summary': retry_summary or previous_summary,
        'evaluations': merged_map,
    }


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


def _cluster_critic_prompt_budget() -> Dict[str, int]:
    config = load_yaml_config()
    return {
        "max_clusters": require_config_int(
            config, "cluster_critic", "max_clusters", env_name="TTS2_CLUSTER_CRITIC_MAX_CLUSTERS"
        ),
        "max_sql_variants": require_config_int(
            config, "cluster_critic", "max_sql_variants", env_name="TTS2_CLUSTER_CRITIC_MAX_SQL_VARIANTS"
        ),
        "max_schema_chars": require_config_int(
            config, "cluster_critic", "max_schema_chars", env_name="TTS2_CLUSTER_CRITIC_MAX_SCHEMA_CHARS"
        ),
        "max_prior_summary_chars": require_config_int(
            config,
            "cluster_critic",
            "max_prior_summary_chars",
            env_name="TTS2_CLUSTER_CRITIC_MAX_PRIOR_SUMMARY_CHARS",
        ),
        "max_tokens": require_config_int(
            config, "cluster_critic", "max_tokens", env_name="TTS2_CLUSTER_CRITIC_MAX_TOKENS"
        ),
        "min_error_clusters": require_config_int(
            config, "cluster_critic", "min_error_clusters", env_name="TTS2_CLUSTER_CRITIC_MIN_ERROR_CLUSTERS"
        ),
    }


def _cluster_rep_has_execution_error(rep) -> bool:
    """Whether a cluster representative is an execution-error/timeout outcome."""
    exec_info = getattr(rep, 'exec_info', None) or {}
    if exec_info.get('timeout', False):
        return True
    if exec_info.get('error_msg'):
        return True
    syntax_valid = bool(
        exec_info.get(
            'syntax_valid',
            getattr(rep, 'valid', False) or exec_info.get('has_result', False),
        )
    )
    return not syntax_valid


def _select_cluster_critic_display_clusters(
    reps: List[Any],
    sizes: List[int],
    max_clusters: int,
    min_error_clusters: int,
) -> tuple[List[Any], List[int], int]:
    """Select prompt clusters while reserving configurable room for error outcomes."""
    paired = list(zip(reps, sizes))
    if max_clusters <= 0 or len(paired) <= max_clusters:
        return list(reps), list(sizes), 0

    non_error = [(rep, size) for rep, size in paired if not _cluster_rep_has_execution_error(rep)]
    error = [(rep, size) for rep, size in paired if _cluster_rep_has_execution_error(rep)]
    reserved_error = min(max(min_error_clusters, 0), len(error), max_clusters)
    non_error_slots = max_clusters - reserved_error
    selected = non_error[:non_error_slots]
    selected.extend(error[:reserved_error])
    if len(selected) < max_clusters:
        selected.extend(non_error[non_error_slots:max_clusters - len(selected)])
    if len(selected) < max_clusters:
        selected.extend(error[reserved_error:max_clusters - len(selected)])

    selected_reps = [rep for rep, _ in selected]
    selected_sizes = [size for _, size in selected]
    return selected_reps, selected_sizes, len(paired) - len(selected)


def _group_critic_max_sql_variants() -> int:
    return require_config_int(
        load_yaml_config(),
        "cluster_critic",
        "max_sql_variants",
        env_name="TTS2_CLUSTER_CRITIC_MAX_SQL_VARIANTS",
    )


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


def _cap_parsed_scores(parsed: Dict[str, Any], cap: float, hard: bool = False) -> Dict[str, Any]:
    """Apply a scalar cap to every parsed score field and recompute confidence."""
    capped = dict(parsed)
    score_dict = _parsed_score_dict(capped)
    score_fields = list(score_dict.keys()) or ['score']
    updated_scores = {}
    for field in score_fields:
        current = score_dict.get(field, capped.get(field, cap))
        value = cap if hard else min(float(current), cap)
        capped[field] = value
        updated_scores[field] = value

    capped['scores'] = updated_scores
    capped['score_fields'] = score_fields
    capped['confidence'] = sum(updated_scores.values()) / len(updated_scores)
    return capped


def _apply_execution_hard_cap(parsed: Dict[str, Any], exec_info: Dict[str, Any]) -> Dict[str, Any]:
    """Apply deterministic execution/checklist score caps while preserving parse failures."""
    if not _parsed_ok(parsed):
        return parsed
    status = _execution_assessment_from_exec_info(exec_info)

    if status in {'error', 'timeout'}:
        score = _get_execution_hard_cap(status)
        capped = _cap_parsed_scores(parsed, score, hard=True)
        capped['issues'] = _ensure_issue_has_fix(
            str(capped.get('issues', '')),
            _repair_issue_for_execution(status, exec_info),
        )
        return capped

    cap = None
    if status == 'valid_empty':
        cap = 6.0

    if cap is None:
        return parsed

    capped = _cap_parsed_scores(parsed, cap, hard=False)
    repair_issue = _repair_issue_for_execution(status, exec_info)
    if repair_issue:
        capped['issues'] = _ensure_issue_has_fix(
            str(capped.get('issues', '')),
            repair_issue,
        )
    return capped


# ==============================================================================
# Prompt Building Functions
# ==============================================================================

def critic_prompt(
    schema: str,
    question: str,
    hint: str,
    sql: str,
    exec_status: str = "Not executed",
    available_targets: list = None,
    gold_sql: Optional[str] = None,
    prompt_name: Optional[str] = None,
    output_checklist: bool = False,
) -> str:
    """
    Build combined prompt for scoring AND target selection (one vLLM call).

    Args:
        schema: Database schema.
        question: Natural language question.
        hint: Per-question evidence/hint.
        sql: SQL query to evaluate
        exec_status: Execution status
        available_targets: Deprecated; ignored.

    Returns:
        Formatted user message string (no system prompt content)
    """
    if gold_sql:
        return SCORE_AND_TARGET_TEMPLATE_WITH_GT.format(
            schema=schema,
            question=question,
            hint=hint,
            sql=sql,
            exec_status=exec_status,
            gold_sql=gold_sql,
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
        template = SCORE_AND_TARGET_TEMPLATE_NO_GT
    elif prompt_name in {'4', '4_score', 'four_score', 'multi', 'multi_score'}:
        template = SCORE_AND_TARGET_TEMPLATE_NO_GT_4_SCORE
    else:
        raise ValueError(
            "Unknown co_evolve.group_critic_prompt: "
            f"{prompt_name}. Expected 1_score or 4_score."
        )

    return template.format(
        schema=schema,
        question=question,
        hint=hint,
        sql=sql,
        exec_status=exec_status,
        no_reference_judging_block=NO_REFERENCE_JUDGING_BLOCK,
        output_checklist_block=STRICT_OUTPUT_CHECKLIST_BLOCK if output_checklist else "",
    )


def critic_group_prompt(
    schema: str,
    question: str,
    hint: str,
    candidates: List[Dict[str, Any]],
    prior_cumulative_summary: str = "",
    available_targets: list = None,
    prompt_name: Optional[str] = None,
    use_cluster_mode: bool = True,
    output_checklist: bool = False,
) -> str:
    """Build one critic prompt for a whole candidate batch of a problem."""
    # Cluster mode: group by execution outcome, including error/empty/timeout.
    if use_cluster_mode:
        from collections import defaultdict
        from memory.score import execution_cluster_key
        clusters = defaultdict(list)
        for cand in candidates:
            key = execution_cluster_key(cand)
            if key is not None:
                clusters[key].append(cand)

        # Sort clusters by size (most common result first)
        sorted_clusters = sorted(clusters.values(), key=len, reverse=True)

        parts = []
        mode_note = "Note: Candidates are grouped by execution outcome (clusters), including errors, empty results, and timeouts. Each entry represents one unique outcome with its cluster size."
        for idx, cluster in enumerate(sorted_clusters, 1):
            rep = max(cluster, key=lambda c: getattr(c, 'utility', 0.0))
            from memory.selection import attach_cluster_sqls
            rep = attach_cluster_sqls(rep, cluster)
            exec_status = get_exec_status_string(rep.exec_info, include_preview=True)
            from base import generator as _generator
            max_variants = _group_critic_max_sql_variants()
            sql_block = _generator.format_sql_variants(
                _generator.get_cluster_sql_variants(rep, max_variants=max_variants),
                max_variants=max_variants,
            )
            parts.append(
                f"""### Cluster {idx} (size={len(cluster)})
{sql_block}
Precomputed execution evidence: {exec_status}
"""
            )
    else:
        # Individual mode: score each candidate separately
        parts = []
        mode_note = ""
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
        schema=schema,
        question=question,
        hint=hint,
        prior_cumulative_summary=prior_cumulative_summary or "None yet.",
        mode_note=mode_note,
        candidates_block="\n".join(parts).strip(),
        execution_error_score=_get_execution_hard_cap('error'),
        execution_timeout_score=_get_execution_hard_cap('timeout'),
        execution_valid_empty_score=_get_execution_hard_cap('valid_empty'),
        no_reference_judging_block=NO_REFERENCE_JUDGING_BLOCK,
        output_checklist_block=STRICT_OUTPUT_CHECKLIST_BLOCK if output_checklist else "",
    )


# ==============================================================================
# Reward Model Reranker
# ==============================================================================


def pairwise_reward_candidate_prompt(question: str, hint: str, cand) -> str:
    clean_question = question
    suffix = "\n\n" + GENERATION_INSTRUCTIONS
    if clean_question.endswith(suffix):
        clean_question = clean_question[:-len(suffix)].rstrip()

    return PAIRWISE_REWARD_CANDIDATE_TEMPLATE.format(
        question=clean_question,
        hint=hint or "",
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
    use_cluster_mode: bool = True,
) -> int:
    """Use a separate reward model to set valid-candidate utilities."""
    prompts = []
    candidate_refs = []  # (problem_idx, valid_i)
    valid_lists = []
    cluster_maps = []  # result_hash -> [valid_indices]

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

        # Cluster mode: group by result_hash, score one rep per cluster
        if use_cluster_mode:
            from collections import defaultdict
            clusters = defaultdict(list)
            for i, cand in enumerate(valid):
                result_hash = cand.exec_info.get('result_hash')
                if result_hash:
                    clusters[result_hash].append(i)
            cluster_maps.append(clusters)

            # Score one representative per cluster (highest utility)
            for cluster_indices in clusters.values():
                rep_idx = max(cluster_indices, key=lambda i: getattr(valid[i], 'utility', 0.0))
                cand = valid[rep_idx]
                prompt = pairwise_reward_candidate_prompt(problem.prompt, getattr(problem, 'hint', ''), cand)
                rendered = render_prompt_fn(prompt, phase="critic")
                prompts.append(_messages_to_reward_text(reward_judge_llm, rendered))
                candidate_refs.append((prob_idx, rep_idx))
        else:
            cluster_maps.append({})
            for i, cand in enumerate(valid):
                prompt = pairwise_reward_candidate_prompt(problem.prompt, getattr(problem, 'hint', ''), cand)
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
        mode_str = "cluster representatives" if use_cluster_mode else "valid candidates"
        logger.detail(f"Reward model: scoring {len(prompts)} {mode_str}")

    if llm_logger:
        llm_logger.log(
            phase="reward_model_score_request",
            iteration=iteration,
            prompts=prompts,
            responses=[[] for _ in prompts],
            problem_indices=[
                _problem_log_idx(problems[prob_idx], prob_idx)
                for prob_idx, _i in candidate_refs
            ],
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
            problem_indices=[
                _problem_log_idx(problems[prob_idx], prob_idx)
                for prob_idx, _i in candidate_refs
            ],
            sampling_params={"api": "pooling_score", "temperature": temperature, "max_tokens": max_tokens},
        )

    score_lists = [[0.0] * len(valid) for valid in valid_lists]
    for score, (prob_idx, i) in zip(scores, candidate_refs):
        score_lists[prob_idx][i] = score
        valid_lists[prob_idx][i].reward_score = score

    # Propagate scores to cluster members in cluster mode
    if use_cluster_mode:
        for prob_idx, (valid, clusters) in enumerate(zip(valid_lists, cluster_maps)):
            for result_hash, cluster_indices in clusters.items():
                rep_idx = max(cluster_indices, key=lambda i: getattr(valid[i], 'utility', 0.0))
                rep_score = score_lists[prob_idx][rep_idx]
                for idx in cluster_indices:
                    score_lists[prob_idx][idx] = rep_score
                    valid[idx].reward_score = rep_score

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
    consistency_bonus_cap: Optional[float] = None,
    consistency_bonus_require_tau_recipient: bool = False,
    # Logging
    logger = None,
    time_logger = None,
    critic_logger = None,
    llm_logger = None,
    iteration: int = 0,
    use_gold_answer_for_teacher: bool = False,
    use_group_critic: bool = False,
    group_critic_prompt_name: Optional[str] = None,
    critic_output_checklist: bool = False,
    use_cluster_mode: bool = True,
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
                if use_group_critic and use_cluster_mode:
                    _score_execution_invalid_candidate(cand)
                    continue

            if skip_llm_scoring:
                cand.score_count = 1
                cand.raw_score = 0.0
                cand.verifier_scores = cand.verifier_scores or {}
                continue

            if not use_group_critic:
                # Build prompt for critic
                exec_status = get_exec_status_string(exec_info, include_preview=True)
                prompt = critic_prompt(
                    schema=problem.schema,
                    question=problem.question,
                    hint=problem.hint,
                    sql=sql,
                    exec_status=exec_status,
                    gold_sql=problem.gold_sql if use_gold_answer_for_teacher else None,
                    prompt_name=group_critic_prompt_name,
                    output_checklist=critic_output_checklist,
                )
                all_prompts.append(render_prompt_fn(prompt, phase="critic"))
                prompt_to_idx.append((prob_idx, cand_idx))

        if use_group_critic and not skip_llm_scoring:
            if use_cluster_mode:
                scored_candidate_indices = _cluster_representative_indices(unscored)
            else:
                scored_candidate_indices = [i for i, cand in enumerate(unscored) if cand.sql]
            if scored_candidate_indices:
                group_candidates = [unscored[i] for i in scored_candidate_indices]
                prompt = critic_group_prompt(
                    schema=problem.schema,
                    question=problem.question,
                    hint=problem.hint,
                    candidates=group_candidates,
                    prior_cumulative_summary=getattr(problem, 'cumulative_summary', '') or '',
                    prompt_name=group_critic_prompt_name,
                    use_cluster_mode=use_cluster_mode,
                    output_checklist=critic_output_checklist,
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
        problem_indices = (
            [_problem_log_idx(problems[prob_idx], prob_idx) for prob_idx, _cand_idxs, _p in grouped_prompts]
            if use_group_critic
            else [_problem_log_idx(problems[pi], pi) for pi, _ci in prompt_to_idx]
        )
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
                        continue
                    else:
                        parsed_bundle = parse_group_score_and_target(response, expected_count=len(cand_indices))
                        _previous_response, previous_bundle = parsed_group_results[retry_idx]
                        merged_bundle = _merge_group_retry_parse(
                            previous_bundle,
                            parsed_bundle,
                            expected_count=len(cand_indices),
                        )
                        parsed_group_results[retry_idx] = (response, merged_bundle)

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

                scored_reps = []
                for local_idx, cand_idx in enumerate(cand_indices, 1):
                    cand = unscored_lists[prob_idx][cand_idx]
                    parsed = parsed_map.get(local_idx)
                    if parsed is None or not _parsed_ok(parsed):
                        parsed = _fallback_parsed_for_missing_critic_eval(cand)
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
                    scored_reps.append(cand)

                # Propagate cluster scores to all members if in cluster mode
                if use_cluster_mode:
                    _propagate_cluster_scores(unscored_lists[prob_idx], scored_reps)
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
                cand = unscored_lists[prob_idx][cand_idx]
                if parsed is None or not _parsed_ok(parsed):
                    parsed = _fallback_parsed_for_missing_critic_eval(cand)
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
            consistency_bonus_cap=consistency_bonus_cap,
            consistency_bonus_require_tau_recipient=consistency_bonus_require_tau_recipient,
            current_iter=iteration,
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
            use_cluster_mode=use_cluster_mode,
        )
        if logger:
            logger.detail(f"Reward model reranked {total_pairwise_valid} valid candidates")

    # Log critic scores AFTER update_scores so confidence/utility are populated
    if critic_logger:
        for prob_idx, (problem, scored) in enumerate(zip(problems, unscored_lists)):
            if scored:
                critic_logger.log_scores(
                    problem_idx=_problem_log_idx(problem, prob_idx),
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


# ==============================================================================
# Cluster Critic: contrastive elimination over execution-equivalent clusters
# ==============================================================================

def _parse_cluster_selection(response: str) -> Dict[str, Any]:
    """Parse cluster critic JSON response. Returns best_cluster (1-indexed), surviving_clusters, cumulative_summary."""
    import json, re
    if not response:
        return {}
    match = re.search(r'\{.*\}', response, re.DOTALL)
    if not match:
        return {}
    try:
        data = json.loads(match.group())
        return {
            'best_cluster': int(data.get('best_cluster', 1)),
            'surviving_clusters': [int(x) for x in data.get('surviving_clusters', [])],
            'reasoning': data.get('reasoning', ''),
            'cumulative_summary': data.get('cumulative_summary', ''),
        }
    except Exception:
        return {}


def _parse_best_of_n_selection(response: str) -> Dict[str, Any]:
    """Parse best-of-N critic response.

    Prefer the compact JSON contract, but accept common fallback forms such as
    a bare integer or "Candidate 3" so small/code models do not fail the rerank
    just because they ignored formatting.
    """
    import json, re
    if not response:
        return {}
    text = str(response).strip()

    def _strip_fence(s: str) -> str:
        s = s.strip()
        if s.startswith("```"):
            s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
            s = re.sub(r"\s*```$", "", s)
        return s.strip()

    def _balanced_json_objects(s: str) -> List[str]:
        objects = []
        start = None
        depth = 0
        in_string = False
        escaped = False
        for i, ch in enumerate(s):
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch == "{":
                if depth == 0:
                    start = i
                depth += 1
            elif ch == "}" and depth > 0:
                depth -= 1
                if depth == 0 and start is not None:
                    objects.append(s[start:i + 1])
                    start = None
        return objects

    text = _strip_fence(text)
    json_matches = [text] + _balanced_json_objects(text) + re.findall(r'\{[^{}]*\}', text, re.DOTALL)
    for match in reversed(json_matches):
        try:
            data = json.loads(match)
            if 'best_candidate' in data:
                return {
                    'best_candidate': int(data.get('best_candidate', 1)),
                    'candidate_1_fatal_error': bool(data.get('candidate_1_fatal_error', False)),
                    'reasoning': data.get('reasoning', ''),
                }
        except Exception:
            continue

    best_match = re.findall(r'"best_candidate"\s*:\s*(\d+)', text, re.IGNORECASE)
    if best_match:
        fatal_match = re.findall(
            r'"candidate_1_fatal_error"\s*:\s*(true|false)',
            text,
            re.IGNORECASE,
        )
        return {
            'best_candidate': int(best_match[-1]),
            'candidate_1_fatal_error': (
                fatal_match[-1].lower() == 'true' if fatal_match else False
            ),
            'reasoning': '',
        }

    patterns = [
        r'\bbest\s+candidate\s*(?:is|:)?\s*(?:candidate\s*)?(\d+)\b',
        r'\banswer\s*(?:is|:)?\s*(?:candidate\s*)?(\d+)\b',
        r'\bchoose\s*(?:candidate\s*)?(\d+)\b',
        r'\bcandidate\s+(\d+)\b',
    ]
    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            return {
                'best_candidate': int(matches[-1]),
                'candidate_1_fatal_error': False,
                'reasoning': '',
            }

    last_line = text.splitlines()[-1].strip() if text.splitlines() else text
    if re.fullmatch(r'\d+', last_line):
        return {
            'best_candidate': int(last_line),
            'candidate_1_fatal_error': False,
            'reasoning': '',
        }
    return {}


def _sanitize_best_of_n_selection(parsed: Dict[str, Any], n_candidates: int) -> Dict[str, Any]:
    """Keep only a valid 1-based candidate index emitted by the best-of-N critic."""
    if not parsed or n_candidates <= 0:
        return {}
    try:
        idx = int(parsed.get('best_candidate'))
    except Exception:
        return {}
    if not 1 <= idx <= n_candidates:
        return {}
    return {
        'best_candidate': idx,
        'candidate_1_fatal_error': bool(parsed.get('candidate_1_fatal_error', False)),
        'reasoning': parsed.get('reasoning', ''),
    }


def _bestofk_context_k(requested_k: int) -> int:
    """How many top candidates the best-of-K critic should compare."""
    value = require_config_int(
        load_yaml_config(),
        'evaluation',
        'best_of_k_context_k',
        env_name="TTS2_BESTOFK_CONTEXT_K",
    )
    if value <= 0:
        return max(1, int(requested_k))
    return min(max(1, int(requested_k)), value)


def _bestofk_require_candidate_1_fatal_error() -> bool:
    """Whether critic rerank may switch away from Candidate 1 without a fatal flag."""
    import os
    env_name = (
        "TTS2_BESTOFK_REQUIRE_FATAL"
        if os.environ.get("TTS2_BESTOFK_REQUIRE_FATAL") is not None
        else "TTS2_BESTOFK_REQUIRE_CANDIDATE_1_FATAL_ERROR"
    )
    return require_config_bool(
        load_yaml_config(),
        'evaluation',
        'best_of_k_require_candidate_1_fatal_error',
        env_name=env_name,
    )


def _normalize_bestofk_sql(sql: str) -> str:
    return " ".join((sql or "").strip().lower().split())


def _bestofk_distinct_context_indices(sqls: List[str], metric_k: int, context_k: int) -> List[int]:
    """Return original indices for the first context_k distinct SQLs in top metric_k."""
    indices = []
    seen_sql = set()
    for idx, sql in enumerate(sqls[:metric_k]):
        key = _normalize_bestofk_sql(sql)
        if not key or key in seen_sql:
            continue
        seen_sql.add(key)
        indices.append(idx)
        if len(indices) >= context_k:
            break
    return indices


def _exec_valid_nonempty(exec_info: Dict[str, Any]) -> bool:
    if not exec_info:
        return False
    return (
        bool(exec_info.get("syntax_valid", False))
        and bool(exec_info.get("has_result", False))
        and not bool(exec_info.get("timeout", False))
        and not exec_info.get("error_msg")
    )


def _exec_shape(exec_info: Dict[str, Any]) -> tuple:
    result = exec_info.get("result") if exec_info else None
    num_rows = exec_info.get("num_rows") if exec_info else None
    if num_rows is None and isinstance(result, list):
        num_rows = len(result)
    first_row = result[0] if isinstance(result, list) and result else None
    if isinstance(first_row, (list, tuple)):
        num_cols = len(first_row)
    elif first_row is None:
        num_cols = 0
    else:
        num_cols = 1
    return (num_rows, num_cols)


def _select_expressions(sql: str) -> List[str]:
    import re
    match = re.search(r"\bselect\s+(.*?)\s+\bfrom\b", sql or "", re.IGNORECASE | re.DOTALL)
    if not match:
        return []
    text = match.group(1)
    parts = []
    current = []
    depth = 0
    for char in text:
        if char == "(":
            depth += 1
        elif char == ")":
            depth = max(0, depth - 1)
        if char == "," and depth == 0:
            expr = "".join(current).strip()
            if expr:
                parts.append(expr)
            current = []
        else:
            current.append(char)
    expr = "".join(current).strip()
    if expr:
        parts.append(expr)
    return parts


def _expr_is_aggregate(expr: str) -> bool:
    import re
    return bool(re.search(r"\b(count|avg|sum|min|max)\s*\(", expr or "", re.IGNORECASE))


def _question_output_order_rule(question: str) -> Optional[str]:
    q = (question or "").strip().lower()
    if not q:
        return None
    if ("for each" in q or "from each" in q) and any(term in q for term in ("how many", "number of", "count")):
        return "group_first"
    if q.startswith(("list the maximum", "find the average", "find the maximum")):
        return "aggregate_first"
    if q.startswith(("what is the maximum", "what is the max", "what is the largest")) and " for " in q:
        return "aggregate_first"
    return None


def _sql_matches_output_order(sql: str, question: str) -> Optional[bool]:
    rule = _question_output_order_rule(question)
    if rule is None:
        return None
    exprs = _select_expressions(sql)
    if len(exprs) < 2:
        return None
    first_is_agg = _expr_is_aggregate(exprs[0])
    if rule == "group_first":
        return not first_is_agg
    if rule == "aggregate_first":
        return first_is_agg
    return None


def _risky_sqlite_exact_features(sql: str) -> set:
    import re
    lowered = (sql or "").lower()
    features = set()
    if re.search(r"\bcast\s*\(", lowered):
        features.add("cast")
    if re.search(r"\btrim\s*\(", lowered):
        features.add("trim")
    if re.search(r"\blike\s+['\"]?%", lowered):
        features.add("broad_like")
    if re.search(r"\bstrftime\s*\(", lowered):
        features.add("strftime")
    if re.search(r"\bis\s+not\s+null\b|!=\s*['\"]null['\"]|<>\s*['\"]null['\"]", lowered):
        features.add("manual_null_filter")
    return features


def _exact_heuristic_bestofk_index(
    question: str,
    sqls: List[str],
    exec_infos: List[Dict[str, Any]],
    K: int,
) -> Optional[Dict[str, Any]]:
    """Return a conservative rank-2/3 override for Spider/SQLite exact pitfalls."""
    config = load_yaml_config()
    if not require_config_bool(
        config,
        'evaluation',
        'best_of_k_exact_heuristic',
        env_name="TTS2_BESTOFK_EXACT_HEURISTIC",
    ):
        return None
    if not sqls:
        return None

    max_rank = min(
        K,
        len(sqls),
        require_config_int(
            config,
            'evaluation',
            'best_of_k_exact_heuristic_max_rank',
            env_name="TTS2_BESTOFK_EXACT_HEURISTIC_MAX_RANK",
        ),
    )
    if max_rank <= 1:
        return None

    c1_info = exec_infos[0] if exec_infos else {}
    c1_sql = sqls[0]
    c1_shape = _exec_shape(c1_info)

    # If utility picked an invalid/empty candidate, prefer the first valid
    # non-empty candidate with the same output arity among rank 2/3.
    if not _exec_valid_nonempty(c1_info):
        for idx in range(1, max_rank):
            info = exec_infos[idx] if idx < len(exec_infos) else {}
            if _exec_valid_nonempty(info):
                return {
                    "index": idx,
                    "reason": "candidate_1_not_valid_nonempty",
                }

    c1_order_ok = _sql_matches_output_order(c1_sql, question)
    if c1_order_ok is False:
        for idx in range(1, max_rank):
            info = exec_infos[idx] if idx < len(exec_infos) else {}
            if not _exec_valid_nonempty(info) or _exec_shape(info) != c1_shape:
                continue
            if _sql_matches_output_order(sqls[idx], question) is True:
                return {
                    "index": idx,
                    "reason": "candidate_1_output_order_mismatch",
                }

    c1_risky = _risky_sqlite_exact_features(c1_sql)
    if c1_risky:
        best = None
        best_removed = 0
        for idx in range(1, max_rank):
            info = exec_infos[idx] if idx < len(exec_infos) else {}
            if not _exec_valid_nonempty(info) or _exec_shape(info) != c1_shape:
                continue
            risky = _risky_sqlite_exact_features(sqls[idx])
            removed = len(c1_risky - risky)
            added = len(risky - c1_risky)
            if removed <= 0 or added > 0:
                continue
            if best is None or removed > best_removed:
                best = idx
                best_removed = removed
        if best is not None:
            return {
                "index": best,
                "reason": "candidate_1_sqlite_exact_risk",
                "candidate_1_risks": sorted(c1_risky),
                "candidate_risks": sorted(_risky_sqlite_exact_features(sqls[best])),
            }

    return None


def _sanitize_cluster_selection(parsed: Dict[str, Any], n_clusters: int) -> Dict[str, Any]:
    """Keep only valid 1-based cluster indices emitted by the cluster critic."""
    if not parsed or n_clusters <= 0:
        return {}

    def _valid_idx(value):
        try:
            idx = int(value)
        except Exception:
            return None
        return idx if 1 <= idx <= n_clusters else None

    surviving = []
    for value in parsed.get('surviving_clusters', []):
        idx = _valid_idx(value)
        if idx is not None and idx not in surviving:
            surviving.append(idx)

    best_idx = _valid_idx(parsed.get('best_cluster'))
    if best_idx is None:
        best_idx = surviving[0] if surviving else None

    return {
        'best_cluster': best_idx,
        'surviving_clusters': surviving,
        'reasoning': parsed.get('reasoning', ''),
        'cumulative_summary': parsed.get('cumulative_summary', ''),
    }


def rerank_best_of_n_candidates(
    pred_records: List[Dict[str, Any]],
    pred_sqls_list: List[List[str]],
    raw_exec_infos_list: Optional[List[List[Dict[str, Any]]]],
    render_prompt_fn,
    critic_llm,
    K: int,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    logger=None,
    time_logger=None,
    llm_logger=None,
    iteration: int = 0,
    candidate_source: str = "",
    include_schema: bool = True,
) -> Dict[str, Any]:
    """
    Rerank each problem's top-K candidates with a critic prompt.

    Returns reordered SQLs/exec_infos where index 0 is the best-of-K choice.
    If a prompt cannot be built or parsed, the original utility order is kept.
    """
    def _record_problem_idx(record: Dict[str, Any], fallback_idx: int) -> int:
        value = record.get("problem_idx", record.get("global_problem_idx", fallback_idx))
        try:
            return int(value)
        except (TypeError, ValueError):
            return fallback_idx

    config = load_yaml_config()
    if temperature is None:
        temperature = require_config_float(
            config,
            'evaluation',
            'best_of_k_temperature',
            env_name="TTS2_BESTOFK_TEMPERATURE",
        )
    if max_tokens is None:
        max_tokens = require_config_int(
            config,
            'evaluation',
            'best_of_k_max_tokens',
            env_name="TTS2_BESTOFK_MAX_TOKENS",
        )
    context_k = _bestofk_context_k(K)
    prompts = []
    active_indices = []
    original_indices = []
    skipped_no_choice = 0

    for prob_idx, sqls in enumerate(pred_sqls_list):
        context_indices = _bestofk_distinct_context_indices(sqls, metric_k=K, context_k=context_k)
        if len(context_indices) <= 1:
            skipped_no_choice += 1
            continue
        top_sqls = [sqls[idx] for idx in context_indices]

        record = pred_records[prob_idx] if prob_idx < len(pred_records) else {}
        exec_infos = (
            raw_exec_infos_list[prob_idx]
            if raw_exec_infos_list and prob_idx < len(raw_exec_infos_list)
            else []
        )
        candidates = []
        for original_idx, sql in zip(context_indices, top_sqls):
            exec_info = exec_infos[original_idx] if original_idx < len(exec_infos) else {}
            candidates.append({"sql": sql, "exec_info": exec_info or {}})

        prompt_text = build_best_of_n_critic_prompt(
            schema=record.get("schema", "") if include_schema else "",
            question=record.get("question", ""),
            hint=record.get("hint", ""),
            candidates=candidates,
            exec_status_fn=lambda ei: get_exec_status_string(ei, include_preview=True),
        )
        prompts.append(render_prompt_fn(prompt_text, phase="critic"))
        active_indices.append(prob_idx)
        original_indices.append(context_indices)

    reranked_sqls = [list(sqls) for sqls in pred_sqls_list]
    reranked_exec_infos = (
        [list(infos) for infos in raw_exec_infos_list]
        if raw_exec_infos_list is not None
        else None
    )
    selections: List[Dict[str, Any]] = [
        {"best_candidate": 1, "original_index": 0, "parsed": False}
        for _ in pred_sqls_list
    ]

    if not prompts:
        return {
            "pred_sqls_list": reranked_sqls,
            "exec_infos_list": reranked_exec_infos,
            "selections": selections,
        }

    if logger:
        logger.detail(
            f"[BestOfK] Reranking {len(prompts)}/{len(pred_sqls_list)} problems "
            f"with context_k={context_k} (metric K={K}); "
            f"skipped_no_choice={skipped_no_choice}"
        )

    from base.llm_exec import execute_with_critic_config
    outputs = execute_with_critic_config(
        critic_llm,
        prompts,
        temperature,
        max_tokens,
        time_logger=time_logger,
        phase="best_of_k_critic",
    )
    if llm_logger:
        llm_logger.log(
            phase="best_of_k",
            iteration=iteration,
            prompts=prompts,
            outputs=outputs,
            problem_indices=[
                _record_problem_idx(
                    pred_records[prob_idx] if prob_idx < len(pred_records) else {},
                    prob_idx,
                )
                for prob_idx in active_indices
            ],
            sampling_params={'n': 1, 'temperature': temperature, 'max_tokens': max_tokens},
            extra={
                'K': context_k,
                'metric_K': K,
                'candidate_source': candidate_source or None,
                'schema_mode': 'with_schema' if include_schema else 'no_schema',
            },
        )

    for prompt_pos, (prob_idx, output) in enumerate(zip(active_indices, outputs)):
        response = _first_output_text(output)
        parsed = _sanitize_best_of_n_selection(
            _parse_best_of_n_selection(response),
            len(original_indices[prompt_pos]),
        )
        if not parsed:
            continue

        sqls_q = reranked_sqls[prob_idx]
        infos_q = (
            reranked_exec_infos[prob_idx]
            if reranked_exec_infos is not None and prob_idx < len(reranked_exec_infos)
            else []
        )
        record = pred_records[prob_idx] if prob_idx < len(pred_records) else {}
        context_indices = original_indices[prompt_pos]
        context_sqls = [sqls_q[idx] for idx in context_indices if idx < len(sqls_q)]
        context_infos = [
            infos_q[idx] if idx < len(infos_q) else {}
            for idx in context_indices
        ]
        heuristic = _exact_heuristic_bestofk_index(
            question=record.get("question", ""),
            sqls=context_sqls,
            exec_infos=context_infos,
            K=len(context_sqls),
        )

        require_fatal = _bestofk_require_candidate_1_fatal_error()
        can_override = (
            parsed["best_candidate"] != 1
            and (
                not require_fatal
                or bool(parsed.get("candidate_1_fatal_error", False))
            )
        )
        heuristic_needs_fatal = (
            heuristic is not None
            and heuristic.get("reason") == "candidate_1_sqlite_exact_risk"
        )
        heuristic_allowed = (
            heuristic is not None
            and (not heuristic_needs_fatal or bool(parsed.get("candidate_1_fatal_error", False)))
        )

        if heuristic_allowed:
            best_zero_idx = context_indices[int(heuristic["index"])]
            override_source = "exact_heuristic"
        elif can_override:
            best_zero_idx = context_indices[parsed["best_candidate"] - 1]
            override_source = "critic"
        else:
            selections[prob_idx] = {
                "best_candidate": 1,
                "original_index": 0,
                "parsed": True,
                "overrode_utility": False,
                "candidate_1_fatal_error": bool(parsed.get("candidate_1_fatal_error", False)),
                "reasoning": parsed.get("reasoning", ""),
            }
            continue

        old_sqls = reranked_sqls[prob_idx]
        reranked_sqls[prob_idx] = (
            [old_sqls[best_zero_idx]]
            + old_sqls[:best_zero_idx]
            + old_sqls[best_zero_idx + 1:]
        )

        if reranked_exec_infos is not None and prob_idx < len(reranked_exec_infos):
            old_infos = reranked_exec_infos[prob_idx]
            selected_info = old_infos[best_zero_idx] if best_zero_idx < len(old_infos) else {}
            reranked_exec_infos[prob_idx] = (
                [selected_info]
                + old_infos[:best_zero_idx]
                + old_infos[best_zero_idx + 1:]
            )

        selections[prob_idx] = {
            "best_candidate": parsed["best_candidate"],
            "original_index": best_zero_idx,
            "parsed": True,
            "overrode_utility": True,
            "override_source": override_source,
            "heuristic": heuristic or {},
            "candidate_1_fatal_error": bool(parsed.get("candidate_1_fatal_error", False)),
            "reasoning": parsed.get("reasoning", ""),
        }

    if logger:
        parsed_count = sum(1 for item in selections if item.get("parsed"))
        override_count = sum(1 for item in selections if item.get("overrode_utility"))
        logger.detail(
            f"[BestOfK] source={candidate_source or 'unknown'} "
            f"parsed={parsed_count}/{len(pred_sqls_list)} active={len(active_indices)} "
            f"overrode={override_count}/{len(pred_sqls_list)} "
            f"schema={'on' if include_schema else 'off'}"
        )

    return {
        "pred_sqls_list": reranked_sqls,
        "exec_infos_list": reranked_exec_infos,
        "selections": selections,
    }


def critic_clusters(
    problems,
    cluster_reps_list: List[List],
    cluster_sizes_list: List[List[int]],
    render_prompt_fn,
    critic_llm,
    temperature: float = 0.1,
    max_tokens: Optional[int] = None,
    logger=None,
    time_logger=None,
    iteration: int = 0,
) -> List[List]:
    """
    Run contrastive cluster critic over all problems.

    For each problem, builds a cluster-comparison prompt and asks the LLM to
    eliminate wrong clusters and rank survivors. Updates problem.cumulative_summary.

    Returns:
        List of ranked cluster rep lists (one per problem, ordered best-first).
        Falls back to original order if parsing fails.
    """
    prompts = []
    active_indices = []
    displayed_reps_list = []
    prompt_char_lengths = []
    omitted_cluster_counts = []
    displayed_non_error_counts = []
    displayed_error_counts = []
    budget = _cluster_critic_prompt_budget()
    max_clusters = budget["max_clusters"]
    min_error_clusters = budget["min_error_clusters"]
    if max_tokens is None:
        max_tokens = budget["max_tokens"]

    for prob_idx, (problem, reps, sizes) in enumerate(
        zip(problems, cluster_reps_list, cluster_sizes_list)
    ):
        if not reps:
            continue

        reps = list(reps)
        sizes = list(sizes)
        display_reps, display_sizes, omitted_count = _select_cluster_critic_display_clusters(
            reps,
            sizes,
            max_clusters,
            min_error_clusters,
        )
        omitted_cluster_counts.append(omitted_count)
        n_error_displayed = sum(1 for rep in display_reps if _cluster_rep_has_execution_error(rep))
        displayed_error_counts.append(n_error_displayed)
        displayed_non_error_counts.append(len(display_reps) - n_error_displayed)

        clean_question = problem.prompt
        suffix = "\n\n" + __import__('prompt.generator', fromlist=['GENERATION_INSTRUCTIONS']).GENERATION_INSTRUCTIONS
        if clean_question.endswith(suffix):
            clean_question = clean_question[:-len(suffix)].rstrip()

        from base import generator as _generator

        prompt_text = build_cluster_critic_prompt(
            schema=problem.schema,
            question=problem.question,
            hint=problem.hint,
            cluster_reps=display_reps,
            cluster_sizes=display_sizes,
            exec_status_fn=lambda ei: get_exec_status_string(ei, include_preview=True),
            prior_cumulative_summary=getattr(problem, 'cumulative_summary', '') or '',
            max_sql_variants=budget["max_sql_variants"],
            max_schema_chars=budget["max_schema_chars"],
            max_prior_summary_chars=budget["max_prior_summary_chars"],
            sql_block_fn=lambda rep, max_variants=budget["max_sql_variants"]: (
                _generator.format_sql_variants(
                    _generator.get_cluster_sql_variants(rep, max_variants=max_variants),
                    max_variants=max_variants,
                )
            ),
        )
        prompt_char_lengths.append(len(prompt_text))
        prompts.append(render_prompt_fn(prompt_text, phase="critic"))
        active_indices.append(prob_idx)
        displayed_reps_list.append(display_reps)

    # Default: original order
    ranked_reps = [list(reps) for reps in cluster_reps_list]

    if not prompts:
        return ranked_reps

    if logger:
        logger.detail(f"[ClusterCritic] Ranking {len(prompts)} problems via cluster elimination...")
        if prompt_char_lengths:
            avg_chars = sum(prompt_char_lengths) / len(prompt_char_lengths)
            max_chars = max(prompt_char_lengths)
            truncated_count = sum(1 for n in omitted_cluster_counts if n > 0)
            avg_non_error = sum(displayed_non_error_counts) / len(displayed_non_error_counts)
            avg_error = sum(displayed_error_counts) / len(displayed_error_counts)
            logger.detail(
                "[ClusterCritic] prompt budget: "
                f"max_clusters={budget['max_clusters']}, "
                f"max_sql_variants={budget['max_sql_variants']}, "
                f"max_schema_chars={budget['max_schema_chars']}, "
                f"max_prior_summary_chars={budget['max_prior_summary_chars']}; "
                f"min_error_clusters={budget['min_error_clusters']}; "
                f"prompt_chars avg={avg_chars:.0f}, max={max_chars}, "
                f"displayed_non_error avg={avg_non_error:.1f}, "
                f"displayed_error avg={avg_error:.1f}, "
                f"truncated_problems={truncated_count}/{len(prompts)}"
            )

    from base.llm_exec import execute_with_critic_config
    outputs = execute_with_critic_config(
        critic_llm, prompts, temperature, max_tokens,
        time_logger=time_logger, phase='cluster_critic',
    )

    for list_idx, (prob_idx, output) in enumerate(zip(active_indices, outputs)):
        response = _first_output_text(output)
        if not response:
            continue
        reps = displayed_reps_list[list_idx]
        all_reps = list(cluster_reps_list[prob_idx])
        parsed = _sanitize_cluster_selection(_parse_cluster_selection(response), len(reps))

        # Reorder reps: best_cluster first, then surviving order, rest appended
        best_idx = parsed.get('best_cluster')
        surviving = parsed.get('surviving_clusters', [])
        if best_idx or surviving:
            order = []
            if best_idx:
                order.append(best_idx - 1)
            for s in surviving:
                si = s - 1
                if si not in order:
                    order.append(si)
            for i in range(len(reps)):
                if i not in order:
                    order.append(i)
            displayed_ranked = [reps[i] for i in order]
            displayed_ids = {id(rep) for rep in reps}
            omitted_reps = [rep for rep in all_reps if id(rep) not in displayed_ids]
            ranked_reps[prob_idx] = displayed_ranked + omitted_reps

        summary_raw = parsed.get('cumulative_summary', '')
        summary = summary_raw.strip() if isinstance(summary_raw, str) else ''
        if summary:
            problems[prob_idx].cumulative_summary = summary
        if logger:
            best_log = best_idx if best_idx is not None else "None"
            logger.detail(
                f"  P{prob_idx}: best=Cluster{best_log}, surviving={surviving}"
            )

    return ranked_reps
