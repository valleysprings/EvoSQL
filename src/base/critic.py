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
    SCORE_AND_TARGET_TEMPLATE_WITH_GT,
    GROUP_SCORE_AND_TARGET_TEMPLATE_NO_GT_1_SCORE,
    GROUP_SCORE_AND_TARGET_TEMPLATE_NO_GT_4_SCORE,
    PAIRWISE_REWARD_CANDIDATE_TEMPLATE,
    build_cluster_critic_prompt,
)
from prompt.generator import GENERATION_INSTRUCTIONS


MUTATION_TARGETS = [
    "SELECT", "FROM", "JOIN", "WHERE", "GROUP_BY", "HAVING",
    "ORDER_BY", "LIMIT", "AGGREGATION", "DISTINCT", "SUBQUERY", "GENERAL",
]

MUTATION_INSTRUCTIONS = {
    "SELECT": "Fix selected columns, expressions, aliases, or remove extra outputs.",
    "FROM": "Fix source tables, aliases, or remove unnecessary tables.",
    "JOIN": "Fix missing joins, join type, join keys, or remove bad joins.",
    "WHERE": "Fix filters, literals, entity/category constraints, or boolean logic.",
    "GROUP_BY": "Fix grouping granularity and non-aggregated selected columns.",
    "HAVING": "Fix post-aggregation filters.",
    "ORDER_BY": "Fix sorting column or direction.",
    "LIMIT": "Fix top/bottom row selection and limit count.",
    "AGGREGATION": "Fix COUNT/SUM/AVG/MAX/MIN, arithmetic, or aggregate granularity.",
    "DISTINCT": "Add or remove DISTINCT if it changes the requested answer.",
    "SUBQUERY": "Fix subquery structure, correlation, or scalar/list semantics.",
    "GENERAL": "Make any required semantic or execution repair.",
}

SCORE_AND_TARGET_TEMPLATE_NO_GT = """Evaluate this SQL query as a strict SQLite Text-to-SQL judge.

Schema:
{schema}

Question: {question}
Hint: {hint}

SQL to evaluate:
```sql
{sql}
```

Precomputed execution evidence: {exec_status}

## Task
Score the candidate and write a concrete issue. No teacher-only reference answer is available.
Use the schema, question, hint, SQL, and precomputed execution evidence only.
Treat `Question` and `Hint` as separate fields; the hint is question-specific evidence.

## Score field
- `score`: overall Text-to-SQL correctness and usefulness, including question alignment, schema validity, SQL logic, requested output shape, and execution-result faithfulness.

Use an integer score from -1 to 10. Scores 9-10 require a truly correct query.
If any material or minor semantic/output/result issue exists, `score` should be <= 4.

## Output
Return exactly this JSON object shape:
{{
  "scores": {{"score": <0-10>}},
  "issues": "<specific fix needed, or 'none' if correct>"
}}
"""

SCORE_AND_TARGET_TEMPLATE_NO_GT_4_SCORE = """Evaluate this SQL query as a strict SQLite Text-to-SQL judge.

Schema:
{schema}

Question: {question}
Hint: {hint}

SQL to evaluate:
```sql
{sql}
```

Precomputed execution evidence: {exec_status}

## Task
Score the candidate on four dimensions and write a concrete issue. No teacher-only reference answer is available.
Use the schema, question, hint, SQL, and precomputed execution evidence only.
Treat `Question` and `Hint` as separate fields; the hint is question-specific evidence.
When the candidate is wrong, `issues` must name both the problem and the repair. Prefer this format: `"problem: ...; fix: ..."`.

## Score fields
- `alignment`: maps the natural-language question to the SQL, including metric, entity, filters, requested outputs, and execution-result faithfulness.
- `schema`: valid SQLite tables/columns/aliases/literals and appropriate schema fields.
- `logic`: joins, filters, grouping, aggregation, arithmetic, ordering, LIMIT, and NULL/zero handling.
- `completeness`: returns exactly the requested columns/rows/shape, no missing or extra output.

Use integer scores from -1 to 10. Scores 9-10 require a truly correct query.
If any material or minor semantic/output/result issue exists, the affected dimension should be <= 4.
Do not use 7-8 for "mostly correct with an issue".

## Output
Return exactly this JSON object shape:
{{
  "scores": {{"alignment": <0-10>, "schema": <0-10>, "logic": <0-10>, "completeness": <0-10>}},
  "issues": "<specific fix needed, or 'none' if correct>"
}}
"""


def _propagate_cluster_scores(candidates: List[Dict[str, Any]], scored_reps: List[Dict[str, Any]]) -> None:
    """
    Propagate scores from cluster representatives to all cluster members.

    When in cluster mode, we only score one representative per cluster.
    This function copies the score from the representative to all other
    candidates with the same execution result.
    """
    from collections import defaultdict

    # Build map: result_hash -> representative with score
    rep_scores = {}
    for rep in scored_reps:
        result_hash = rep.exec_info.get('result_hash')
        if result_hash and (getattr(rep, 'verifier_scores', None) or getattr(rep, 'raw_score', 0.0) > 0):
            rep_scores[result_hash] = rep

    # Propagate scores to all candidates with matching result_hash
    for cand in candidates:
        result_hash = cand.exec_info.get('result_hash')
        if result_hash and result_hash in rep_scores:
            rep = rep_scores[result_hash]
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


def _cluster_representative_indices(candidates: List[Dict[str, Any]]) -> List[int]:
    """Return one candidate index per execution-result cluster, matching group prompt order."""
    from collections import defaultdict

    clusters = defaultdict(list)
    for idx, cand in enumerate(candidates):
        result_hash = cand.exec_info.get('result_hash')
        if result_hash:
            clusters[result_hash].append((idx, cand))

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
    schema: str,
    question: str,
    hint: str,
    sql: str,
    exec_status: str = "Not executed",
    available_targets: list = None,
    gold_sql: Optional[str] = None,
    prompt_name: Optional[str] = None,
) -> str:
    """
    Build combined prompt for scoring AND target selection (one vLLM call).

    Args:
        schema: Database schema.
        question: Natural language question.
        hint: Per-question evidence/hint.
        sql: SQL query to evaluate
        exec_status: Execution status
        available_targets: List of mutation targets

    Returns:
        Formatted user message string (no system prompt content)
    """
    if available_targets is None:
        available_targets = MUTATION_TARGETS

    targets_list = "\n".join([f"- {t}: {MUTATION_INSTRUCTIONS.get(t, '')}" for t in available_targets])
    if gold_sql:
        return SCORE_AND_TARGET_TEMPLATE_WITH_GT.format(
            schema=schema,
            question=question,
            hint=hint,
            sql=sql,
            exec_status=exec_status,
            targets_list=targets_list,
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
        targets_list=targets_list,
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
) -> str:
    """Build one critic prompt for a whole candidate batch of a problem."""
    if available_targets is None:
        available_targets = MUTATION_TARGETS

    targets_list = "\n".join([f"- {t}: {MUTATION_INSTRUCTIONS.get(t, '')}" for t in available_targets])

    # Cluster mode: group by execution result
    if use_cluster_mode:
        from collections import defaultdict
        clusters = defaultdict(list)
        for cand in candidates:
            result_hash = cand.exec_info.get('result_hash')
            if result_hash:
                clusters[result_hash].append(cand)

        # Sort clusters by size (most common result first)
        sorted_clusters = sorted(clusters.values(), key=len, reverse=True)

        parts = []
        mode_note = "Note: Candidates are grouped by execution result (clusters). Each entry represents one unique result with its cluster size."
        for idx, cluster in enumerate(sorted_clusters, 1):
            rep = max(cluster, key=lambda c: getattr(c, 'utility', 0.0))
            exec_status = get_exec_status_string(rep.exec_info, include_preview=True)
            parts.append(
                f"""### Cluster {idx} (size={len(cluster)})
SQL:
```sql
{rep.sql}
```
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
                prompt = pairwise_reward_candidate_prompt(problem.prompt, cand)
                rendered = render_prompt_fn(prompt, phase="critic")
                prompts.append(_messages_to_reward_text(reward_judge_llm, rendered))
                candidate_refs.append((prob_idx, rep_idx))
        else:
            cluster_maps.append({})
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
        mode_str = "cluster representatives" if use_cluster_mode else "valid candidates"
        logger.detail(f"Reward model: scoring {len(prompts)} {mode_str}")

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
    # Logging
    logger = None,
    time_logger = None,
    critic_logger = None,
    llm_logger = None,
    iteration: int = 0,
    use_gold_answer_for_teacher: bool = False,
    use_group_critic: bool = False,
    group_critic_prompt_name: Optional[str] = None,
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

                scored_reps = []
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
            use_cluster_mode=use_cluster_mode,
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


def critic_clusters(
    problems,
    cluster_reps_list: List[List],
    cluster_sizes_list: List[List[int]],
    render_prompt_fn,
    critic_llm,
    temperature: float = 0.1,
    max_tokens: int = 512,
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

    for prob_idx, (problem, reps, sizes) in enumerate(
        zip(problems, cluster_reps_list, cluster_sizes_list)
    ):
        if not reps:
            continue

        clean_question = problem.prompt
        suffix = "\n\n" + __import__('prompt.generator', fromlist=['GENERATION_INSTRUCTIONS']).GENERATION_INSTRUCTIONS
        if clean_question.endswith(suffix):
            clean_question = clean_question[:-len(suffix)].rstrip()

        prompt_text = build_cluster_critic_prompt(
            schema=problem.schema,
            question=problem.question,
            hint=problem.hint,
            cluster_reps=reps,
            cluster_sizes=sizes,
            exec_status_fn=lambda ei: get_exec_status_string(ei, include_preview=True),
            prior_cumulative_summary=getattr(problem, 'cumulative_summary', '') or '',
        )
        prompts.append(render_prompt_fn(prompt_text, phase="critic"))
        active_indices.append(prob_idx)

    # Default: original order
    ranked_reps = [list(reps) for reps in cluster_reps_list]

    if not prompts:
        return ranked_reps

    if logger:
        logger.detail(f"[ClusterCritic] Scoring {len(prompts)} problems via cluster elimination...")

    from base.llm_exec import execute_with_critic_config
    outputs = execute_with_critic_config(
        critic_llm, prompts, temperature, max_tokens,
        time_logger=time_logger, phase='cluster_critic',
    )

    for list_idx, (prob_idx, output) in enumerate(zip(active_indices, outputs)):
        response = _first_output_text(output)
        if not response:
            continue
        parsed = _parse_cluster_selection(response)
        reps = cluster_reps_list[list_idx]

        # Reorder reps: best_cluster first, then surviving order, rest appended
        best_idx = parsed.get('best_cluster', 1)
        surviving = parsed.get('surviving_clusters', [])
        if best_idx or surviving:
            order = []
            if best_idx and 1 <= best_idx <= len(reps):
                order.append(best_idx - 1)
            for s in surviving:
                si = s - 1
                if 0 <= si < len(reps) and si not in order:
                    order.append(si)
            for i in range(len(reps)):
                if i not in order:
                    order.append(i)
            ranked_reps[list_idx] = [reps[i] for i in order]

        summary_raw = parsed.get('cumulative_summary', '')
        summary = summary_raw.strip() if isinstance(summary_raw, str) else ''
        if summary:
            problems[prob_idx].cumulative_summary = summary
        if logger:
            logger.detail(
                f"  P{prob_idx}: best=Cluster{best_idx}, surviving={surviving}"
            )

    return ranked_reps
