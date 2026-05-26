"""
LLM Response Parsing Utilities.

Centralized parsing functions for extracting structured data from LLM responses.
This module handles:
1. SQL extraction from model responses
2. Verifier score/target parsing
"""

import re
import json as json_module
from typing import Dict, Any, Optional, List

from utils.parser.args import get_nested, load_yaml_config, require_config_float

MUTATION_TARGETS = [
    "SELECT", "FROM", "JOIN", "WHERE", "GROUP_BY", "HAVING",
    "ORDER_BY", "LIMIT", "AGGREGATION", "DISTINCT", "SUBQUERY", "GENERAL",
]


def _get_parse_failure_score() -> float:
    """Read parse-failure score from evolve_config.yaml."""
    return require_config_float(load_yaml_config(), 'critic', 'parse_failure_score')


# =============================================================================
# SQL EXTRACTION FROM LLM RESPONSES
# =============================================================================

def extract_sql_from_response(response: str) -> str:
    """
    Extract SQL query from model response.

    Primary: SQL code block (```sql ... ```)
    Returns empty string if no code block found - caller should handle fallback.

    Args:
        response: Model response text

    Returns:
        Extracted SQL query string, or empty string if not found
    """
    if not response:
        return ""

    # Primary: SQL code block
    pattern = r"```sql\s*(.*?)\s*```"
    matches = re.findall(pattern, response, re.DOTALL | re.IGNORECASE)
    if matches:
        return matches[-1].strip()

    # Also try generic code block with SQL content.
    pattern = r"```\s*((?:SELECT|WITH)\b.*?)\s*```"
    matches = re.findall(pattern, response, re.DOTALL | re.IGNORECASE)
    if matches:
        return matches[-1].strip()

    # Return empty - caller should handle fallback at batch level
    return ""


def extract_sql_from_response_fallback(response: str) -> str:
    """
    Fallback SQL extraction - only used when primary extraction fails for ALL candidates.

    Args:
        response: Model response text

    Returns:
        Extracted SQL query string, or empty string if not found
    """
    if not response:
        return ""

    # Try answer tags
    pattern = r"<answer>\s*(.*?)\s*</answer>"
    matches = re.findall(pattern, response, re.DOTALL | re.IGNORECASE)
    if matches:
        sql = matches[-1].strip()
        sql = re.sub(r"```sql\s*", "", sql, flags=re.IGNORECASE)
        sql = re.sub(r"\s*```", "", sql)
        if re.search(r'\b(?:SELECT|WITH)\b.*\bFROM\b', sql, re.IGNORECASE | re.DOTALL):
            return sql.strip()

    # Raw CTE statement. Handle this before raw SELECT so we do not start
    # inside the CTE body and drop the leading WITH clause.
    pattern = r"\bWITH(?:\s+RECURSIVE)?\b[\s\S]+?(?:;|$)"
    matches = []
    for match in re.finditer(pattern, response, re.IGNORECASE):
        sql = match.group(0).strip()
        if sql.endswith(';'):
            sql = sql[:-1].rstrip()
        if (
            re.search(r'\bAS\s*\(', sql, re.IGNORECASE)
            and re.search(r'\bSELECT\b[\s\S]+\bFROM\b', sql, re.IGNORECASE)
        ):
            matches.append(sql)
    if matches:
        return matches[-1]

    # Raw SELECT statement
    pattern = r"(SELECT\s+(?:DISTINCT\s+)?(?:\*|[\w\s,`'\[\]().*]+)\s+FROM\s+.+?)(?:;|$)"
    matches = re.findall(pattern, response, re.DOTALL | re.IGNORECASE)
    if matches:
        sql = matches[-1].strip()
        if not re.search(r'^\d+\.\s', sql, re.MULTILINE) and not re.search(r'^-\s', sql, re.MULTILINE):
            return sql

    # Last resort
    pattern = r"(SELECT\s+.+?\s+FROM\s+.+?)(?:;|$)"
    matches = re.findall(pattern, response, re.DOTALL | re.IGNORECASE)
    if matches:
        sql = matches[-1].strip()
        if not re.search(r'^\d+\.\s', sql, re.MULTILINE) and not re.search(r'^-\s', sql, re.MULTILINE):
            return sql

    return ""


# =============================================================================
# VERIFIER RESPONSE PARSING
# =============================================================================

def _iter_json_objects(response: str) -> List[Dict[str, Any]]:
    """Return valid JSON objects found in code fences or raw text, in order."""
    objects: List[Dict[str, Any]] = []

    for match in re.finditer(r'```(?:json)?\s*([\s\S]*?)\s*```', response):
        payload = match.group(1).strip()
        if not payload.startswith('{'):
            continue
        try:
            data = json_module.loads(payload)
            if isinstance(data, dict):
                objects.append(data)
        except (json_module.JSONDecodeError, ValueError, TypeError):
            pass

    brace_count = 0
    start_idx = -1
    for i, char in enumerate(response):
        if char == '{':
            if brace_count == 0:
                start_idx = i
            brace_count += 1
        elif char == '}':
            brace_count -= 1
            if brace_count == 0 and start_idx >= 0:
                json_str = response[start_idx:i+1]
                try:
                    data = json_module.loads(json_str)
                    if isinstance(data, dict):
                        objects.append(data)
                except (json_module.JSONDecodeError, ValueError, TypeError):
                    pass
                start_idx = -1

    return objects


def _try_parse_json_format(response: str) -> Optional[Dict[str, Any]]:
    """
    Try to parse JSON format output from trained critic model.

    Expected JSON format:
    {
        "scores": {"alignment": 10, "schema": 10, "logic": 4, "completeness": 6, "confidence": 4},
        "target": "WHERE",
        "reasoning": "..."
    }

    Returns:
        Parsed result dict if successful, None otherwise
    """
    for data in _iter_json_objects(response):
        result = _parse_json_data(data)
        if result:
            return result

    return None


def _extract_json_object(response: str) -> Optional[Dict[str, Any]]:
    """Extract the group critic JSON object from response."""
    objects = _iter_json_objects(response)
    for data in objects:
        if isinstance(data.get("evaluations"), list):
            return data
    return objects[0] if objects else None


def _parse_json_data(data: Dict) -> Optional[Dict[str, Any]]:
    """
    Parse JSON data dict into result format.

    Expected JSON format:
    {
        "reasoning": "<step-by-step analysis>",
        "score": 0-10,
        # or:
        "scores": {"alignment": 0-10, "schema": 0-10, "logic": 0-10, "completeness": 0-10},
        "requirement_checklist": [{"requirement": "...", "status": "met|partial|missing", "evidence": "..."}],
        "discrepancy_summary": "<semantic gap or 'none'>",
        "root_causes": [{"clause": "WHERE", "cause": "..."}],
        "issues": "<specific issues found>",
        "matches_reference_semantics": true,
        "used_reference_signal": false,
        "target": ["TARGET1", "TARGET2"]
    }

    CONFIDENCE = avg(actual returned score rubrics)
    """
    if not isinstance(data, dict):
        return None

    # Check if it has expected keys
    if 'score' not in data and 'scores' not in data and 'target' not in data:
        return None

    result = {
        'issues': '',
        'reasoning': '',
        'target': None,
        'targets': [],
        'scores': {},
        'score_fields': [],
        'verification_sqls': [],
        'requirement_checklist': [],
        'discrepancy_summary': '',
        'root_causes': [],
        'matches_reference_semantics': None,
        'used_reference_signal': None,
        'parsed': False,
    }

    try:
        # Extract the actual score rubrics returned by the prompt. Single-score
        # prompts should remain single-score; do not expand them to four fields.
        raw_scores = data.get('scores')
        if raw_scores is None and 'score' in data:
            raw_scores = {'score': data.get('score')}
        elif raw_scores is None and 'confidence' in data:
            raw_scores = {'score': data.get('confidence')}

        if raw_scores is None:
            raise ValueError("Missing 'score' or 'scores' field")
        if isinstance(raw_scores, (int, float, str)):
            raw_scores = {'score': raw_scores}
        if not isinstance(raw_scores, dict):
            raise ValueError(f"'scores' must be dict or scalar, got {type(raw_scores)}")

        normalized_scores = {}
        for key, value in raw_scores.items():
            field = 'alignment' if key == 'syntax' else str(key)
            if field == 'confidence':
                field = 'score'
            normalized_scores[field] = min(10, max(-1, float(value)))

        if not normalized_scores:
            raise ValueError("No parseable score fields")

        result['scores'] = normalized_scores
        result['score_fields'] = list(normalized_scores.keys())
        for field, value in normalized_scores.items():
            result[field] = value
        result['parsed'] = True

        result['confidence'] = sum(normalized_scores.values()) / len(normalized_scores)

    except (ValueError, KeyError, TypeError) as e:
        # Parse failed - make malformed critic outputs obvious in logs/data.
        parse_failure_score = _get_parse_failure_score()
        result['confidence'] = parse_failure_score
        result['scores'] = {}
        result['score_fields'] = []
        result['parse_error'] = str(e)

    # Extract target(s) - optional legacy field
    try:
        raw_target = data.get('target') or data.get('targets')
        if raw_target is not None:
            targets = []
            if isinstance(raw_target, list):
                for t in raw_target:
                    t = _normalize_target(str(t).upper())
                    if t and t in MUTATION_TARGETS:
                        targets.append(t)
            elif isinstance(raw_target, str):
                for t in raw_target.replace(',', ' ').split():
                    t = _normalize_target(t.upper())
                    if t and t in MUTATION_TARGETS:
                        targets.append(t)

            seen = set()
            unique_targets = []
            for t in targets:
                if t not in seen:
                    seen.add(t)
                    unique_targets.append(t)

            result['targets'] = unique_targets
            result['target'] = unique_targets[0] if unique_targets else None
    except (KeyError, TypeError, AttributeError):
        result['targets'] = []
        result['target'] = None

    # Extract issues (optional)
    issues = data.get('issues')
    if issues and str(issues).lower() != 'none':
        result['issues'] = str(issues)

    # Extract reasoning (optional)
    reasoning = data.get('reasoning')
    if reasoning:
        result['reasoning'] = str(reasoning)[:2000]  # Keep more for aggregation

    # Extract richer diagnosis fields
    discrepancy_summary = data.get('discrepancy_summary')
    if discrepancy_summary and str(discrepancy_summary).strip().lower() != 'none':
        result['discrepancy_summary'] = str(discrepancy_summary).strip()[:1000]

    result['root_causes'] = _normalize_root_causes(data.get('root_causes'))
    result['requirement_checklist'] = _normalize_requirement_checklist(data.get('requirement_checklist'))

    result['matches_reference_semantics'] = _normalize_bool(data.get('matches_reference_semantics'))
    result['used_reference_signal'] = _normalize_bool(data.get('used_reference_signal'))

    if result['matches_reference_semantics'] is None:
        result['matches_reference_semantics'] = False

    # Extract verification SQLs (for multi-hop reasoning)
    verification_sqls = data.get('verification_sqls', None)
    if verification_sqls and isinstance(verification_sqls, list):
        valid_verifications = []
        for v in verification_sqls:
            if not isinstance(v, dict):
                continue
            sql = v.get('sql', '')
            if sql and isinstance(sql, str) and 'SELECT' in sql.upper():
                valid_verifications.append({
                    'purpose': str(v.get('purpose', 'check'))[:50],
                    'sql': sql.strip(),
                })
        result['verification_sqls'] = valid_verifications[:3]  # Max 3 verification SQLs

    return result


def _normalize_target(target: str) -> str:
    """Normalize target name to standard format."""
    if target in ("GROUP", "GROUPBY", "GROUP BY"):
        return "GROUP_BY"
    elif target in ("ORDER", "ORDERBY", "ORDER BY"):
        return "ORDER_BY"
    elif target == "NONE":
        return "GENERAL"
    return target


def _normalize_bool(value: Any) -> Optional[bool]:
    """Normalize JSON-ish bool values."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "yes", "1"}:
            return True
        if lowered in {"false", "no", "0"}:
            return False
    return None


def _normalize_root_causes(value: Any) -> List[Dict[str, str]]:
    """Normalize root_causes payload."""
    if not isinstance(value, list):
        return []

    normalized = []
    for item in value:
        if isinstance(item, dict):
            clause = _normalize_target(str(item.get('clause', '')).upper())
            cause = str(item.get('cause', '')).strip()
            if clause in MUTATION_TARGETS and clause != "NONE" and cause:
                normalized.append({'clause': clause, 'cause': cause[:500]})
        elif isinstance(item, str):
            text = item.strip()
            if text:
                normalized.append({'clause': 'GENERAL', 'cause': text[:500]})
    return normalized[:6]


def _normalize_requirement_checklist(value: Any) -> List[Dict[str, str]]:
    """Normalize requirement checklist payload."""
    if not isinstance(value, list):
        return []

    normalized = []
    for item in value:
        if not isinstance(item, dict):
            continue
        requirement = str(item.get('requirement', '')).strip()
        status = str(item.get('status', '')).strip().lower()
        evidence = str(item.get('evidence', '')).strip()
        if not requirement:
            continue
        if status not in {'met', 'partial', 'missing'}:
            status = 'partial'
        normalized.append({
            'requirement': requirement[:300],
            'status': status,
            'evidence': evidence[:500],
        })
    return normalized[:12]


def parse_score_and_target(response: str) -> Dict[str, Any]:
    """
    Parse JSON format score + target response from detector/critic model.

    Expected JSON format:
    {
        "reasoning": "<step-by-step analysis>",
        "score": 0-10,
        // or
        "scores": {"alignment": 0-10, "schema": 0-10, "logic": 0-10, "completeness": 0-10},
        "issues": "<specific issues found>",
        "target": "<mutation target>"
    }

    CONFIDENCE = avg(actual returned score rubrics)

    Args:
        response: Raw detector response text (should contain JSON)

    Returns:
        Dict with keys:
            - scores: actual returned score rubrics
            - score_fields: score rubric names
            - confidence: float (computed = avg of returned rubrics)
            - issues: str
            - reasoning: str (detector's analysis chain)
            - target: str or None (None means parse failed)
    """
    # Default result for parse failures
    parse_failure_score = _get_parse_failure_score()
    result = {
        'confidence': parse_failure_score,
        'scores': {},
        'score_fields': [],
        'issues': 'Parse failed',
        'reasoning': '',
        'target': None,
        'targets': [],
        'requirement_checklist': [],
        'discrepancy_summary': '',
        'root_causes': [],
        'matches_reference_semantics': False,
        'used_reference_signal': False,
        'parsed': False,
    }

    # Try to parse JSON format
    json_result = _try_parse_json_format(response)
    if json_result is not None:
        return json_result

    # JSON parse failed - return default with confidence=0
    return result


def parse_group_score_and_target(response: str, expected_count: Optional[int] = None) -> Dict[str, Any]:
    """
    Parse group critic response.

    Expected format:
    {"evaluations": [{"candidate_index": 1, ...single-candidate payload...}, ...]}
    """
    result: Dict[int, Dict[str, Any]] = {}
    data = _extract_json_object(response)
    if not data:
        return {"cumulative_summary": "", "evaluations": result}

    evaluations = data.get("evaluations")
    if not isinstance(evaluations, list):
        return {
            "cumulative_summary": _normalize_group_cumulative_summary(data.get("cumulative_summary")),
            "evaluations": result,
        }

    for idx, item in enumerate(evaluations, 1):
        if not isinstance(item, dict):
            continue
        candidate_index = item.get("candidate_index", idx)
        try:
            candidate_index = int(candidate_index)
        except (ValueError, TypeError):
            candidate_index = idx
        parsed = _parse_json_data(item)
        if parsed is not None:
            result[candidate_index] = parsed

    if expected_count is not None:
        for i in range(1, expected_count + 1):
            result.setdefault(i, parse_score_and_target(""))

    return {
        "cumulative_summary": _normalize_group_cumulative_summary(data.get("cumulative_summary")),
        "evaluations": result,
    }


def _normalize_group_cumulative_summary(value: Any) -> str:
    """Normalize cumulative summary."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()[:3000]
    if isinstance(value, dict):
        return json_module.dumps(value, ensure_ascii=False)[:3000]
    return str(value).strip()[:3000]


# =============================================================================
# VERIFICATION SQL PARSING
# =============================================================================

def parse_verification_response(response: str) -> List[Dict[str, Any]]:
    """
    Parse verification SQL response from LLM.

    Expected JSON format:
    {
        "verifications": [
            {"purpose": "count_check", "description": "...", "sql": "SELECT ..."},
            {"purpose": "range_check", "description": "...", "sql": "SELECT ..."},
            ...
        ]
    }

    Args:
        response: Raw LLM response text

    Returns:
        List of verification dicts with keys: purpose, description, sql
        Returns empty list if parse fails
    """
    import json as json_module

    # Try to find JSON in code block
    code_block_match = re.search(r'```(?:json)?\s*(\{[\s\S]*?\})\s*```', response)
    if code_block_match:
        try:
            data = json_module.loads(code_block_match.group(1))
            if 'verifications' in data and isinstance(data['verifications'], list):
                return _validate_verifications(data['verifications'])
        except (json_module.JSONDecodeError, ValueError, TypeError):
            pass

    # Try to find raw JSON
    brace_count = 0
    start_idx = -1
    for i, char in enumerate(response):
        if char == '{':
            if brace_count == 0:
                start_idx = i
            brace_count += 1
        elif char == '}':
            brace_count -= 1
            if brace_count == 0 and start_idx >= 0:
                json_str = response[start_idx:i+1]
                try:
                    data = json_module.loads(json_str)
                    if 'verifications' in data and isinstance(data['verifications'], list):
                        return _validate_verifications(data['verifications'])
                except (json_module.JSONDecodeError, ValueError, TypeError):
                    pass
                start_idx = -1

    return []


def _validate_verifications(verifications: List[Dict]) -> List[Dict[str, Any]]:
    """Validate and clean verification list."""
    valid = []
    for v in verifications:
        if not isinstance(v, dict):
            continue
        sql = v.get('sql', '')
        if not sql or not isinstance(sql, str):
            continue
        # Must contain SELECT
        if 'SELECT' not in sql.upper():
            continue
        valid.append({
            'purpose': str(v.get('purpose', 'unknown')),
            'description': str(v.get('description', ''))[:1000],
            'sql': sql.strip(),
        })
    return valid[:5]  # Max 5 verification SQLs


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def _format_exec_result_preview(result: Any, max_rows: int = 6, max_chars: int = 1200) -> str:
    """Format a compact execution-result preview for critic prompts."""
    if result is None:
        return ""

    preview = result
    if isinstance(result, list) and len(result) > max_rows:
        head_count = max_rows // 2
        tail_count = max_rows - head_count
        preview = {
            "head": result[:head_count],
            "tail": result[-tail_count:],
            "omitted_rows": len(result) - max_rows,
        }

    try:
        text = json_module.dumps(preview, ensure_ascii=False)
    except (TypeError, ValueError):
        text = str(preview)

    if isinstance(result, list) and len(result) > max_rows:
        text = f"{text} ({len(result)} rows total)"

    if len(text) > max_chars:
        text = text[:max_chars].rstrip() + "..."

    return text


def _flatten_exec_result_values(result: Any) -> list:
    """Return scalar values from common SQL result shapes."""
    if result is None:
        return []
    if isinstance(result, list):
        values = []
        for row in result:
            if isinstance(row, (list, tuple)):
                values.extend(row)
            else:
                values.append(row)
        return values
    if isinstance(result, tuple):
        values = []
        for row in result:
            if isinstance(row, (list, tuple)):
                values.extend(row)
            else:
                values.append(row)
        return values
    return [result]


def _exec_result_quality_flags(result: Any) -> list:
    values = _flatten_exec_result_values(result)
    if not values:
        return []
    null_count = sum(1 for value in values if value is None)
    if null_count == len(values):
        return ["all_null_values"]
    if null_count:
        return ["contains_null_values"]
    return []


def get_exec_status_string(exec_info: Dict[str, Any], include_preview: bool = False) -> str:
    """
    Convert execution info to human-readable string.

    Args:
        exec_info: Execution result dict

    Returns:
        Status string with a machine-readable execution assessment.
    """
    if not exec_info:
        return "not_executed; exec_info=<missing>"
    if exec_info.get('timeout', False):
        error_msg = exec_info.get('error_msg') or 'Execution timeout'
        return f"timeout; error_msg={str(error_msg)[:120]}"
    if exec_info.get('error_msg'):
        return f"error; error_msg={str(exec_info['error_msg'])[:120]}"
    if exec_info.get('syntax_valid', False):
        if exec_info.get('has_result', False):
            status = f"valid_nonempty; num_rows={exec_info.get('num_rows', 0)}"
            quality_flags = _exec_result_quality_flags(exec_info.get('result'))
            if quality_flags:
                status = f"{status}; result_quality={','.join(quality_flags)}"
            if include_preview:
                preview = _format_exec_result_preview(exec_info.get('result'))
                if preview:
                    status = f"{status}; result_preview={preview}"
            return status
        status = f"valid_empty; num_rows={exec_info.get('num_rows', 0)}"
        if include_preview:
            status = f"{status}; result_preview=[]"
        return status
    return "error; error_msg=Invalid SQL"


# =============================================================================
# ADAPTIVE PARSING (for co-evolve experience mode)
# =============================================================================

def parse_group_strategy(response: str, num_groups: int, max_auxiliary: int = 2) -> Dict[str, Any]:
    """
    Parse pre-evaluation response for group strategies.

    Expected JSON format:
    {
        "difficulty": "easy|medium|hard",
        "num_auxiliary_groups": 0|1|2,
        "auxiliary_type": "value_check|count_check|schema_explore|result_verify",
        "suggestions": ["what to check 1", "what to check 2"]
    }

    Args:
        response: Raw LLM response
        num_groups: Total number of groups
        max_auxiliary: Maximum auxiliary groups allowed

    Returns:
        Dict with keys: difficulty, auxiliary_groups, auxiliary_types, suggestions
    """
    import json as json_module

    result = {
        'difficulty': 'medium',
        'auxiliary_groups': [],
        'auxiliary_types': {},
        'suggestions': [],
    }

    # Try to find JSON in code block
    code_block_match = re.search(r'```(?:json)?\s*(\{[\s\S]*?\})\s*```', response)
    json_str = code_block_match.group(1) if code_block_match else None

    # Try raw JSON if no code block
    if not json_str:
        brace_match = re.search(r'\{[\s\S]*\}', response)
        json_str = brace_match.group(0) if brace_match else None

    if json_str:
        try:
            parsed = json_module.loads(json_str)
            result['difficulty'] = parsed.get('difficulty', 'medium')
            result['suggestions'] = parsed.get('suggestions', [])

            # Parse auxiliary groups
            aux_count = parsed.get('num_auxiliary_groups', 0)
            aux_count = min(aux_count, max_auxiliary, num_groups)
            result['auxiliary_groups'] = list(range(aux_count))

            # Parse auxiliary type (uniform for all aux groups)
            aux_type = parsed.get('auxiliary_type', 'value_check')
            for g in result['auxiliary_groups']:
                result['auxiliary_types'][g] = aux_type
        except (json_module.JSONDecodeError, ValueError, TypeError):
            pass

    return result


def parse_auxiliary_sql_response(response: str) -> List[Dict[str, Any]]:
    """
    Parse auxiliary SQL generation response.

    Expected JSON format:
    {
        "auxiliary_sqls": [
            {"purpose": "value_check", "description": "...", "sql": "SELECT ..."},
            ...
        ]
    }

    Args:
        response: Raw LLM response

    Returns:
        List of auxiliary SQL dicts with keys: purpose, description, sql
    """
    import json as json_module

    # Try JSON in code block
    code_block_match = re.search(r'```(?:json)?\s*(\{[\s\S]*?\})\s*```', response)
    if code_block_match:
        try:
            data = json_module.loads(code_block_match.group(1))
            if 'auxiliary_sqls' in data:
                return _validate_auxiliary_sqls(data['auxiliary_sqls'])
        except (json_module.JSONDecodeError, ValueError, TypeError):
            pass

    # Fallback: extract SQL blocks
    sql_matches = re.findall(r'```sql\s*(.*?)\s*```', response, re.DOTALL)
    return [{'purpose': 'check', 'description': '', 'sql': sql.strip()} for sql in sql_matches if sql.strip()]


def _validate_auxiliary_sqls(sqls: List[Dict]) -> List[Dict[str, Any]]:
    """Validate and clean auxiliary SQL list."""
    valid = []
    for s in sqls:
        if not isinstance(s, dict):
            continue
        sql = s.get('sql', '')
        if not sql or not isinstance(sql, str):
            continue
        valid.append({
            'purpose': str(s.get('purpose', 'check')),
            'description': str(s.get('description', ''))[:200],
            'sql': sql.strip(),
        })
    return valid


def parse_adaptive_score_response(response: str) -> Dict[str, Any]:
    """
    Parse scoring response for candidates and experience.

    Expected JSON format:
    {
        "candidate_scores": [
            {"id": 1, "alignment": 8, "schema": 7, "logic": 6, "completeness": 7, "issues": "...", "target": "WHERE"},
            ...
        ],
        "experience_scores": [
            {"id": 1, "usefulness": 8, "reason": "..."},
            ...
        ]
    }

    Args:
        response: Raw LLM response

    Returns:
        Dict with keys: candidate_scores, experience_scores
    """
    import json as json_module

    result = {
        'candidate_scores': [],
        'experience_scores': [],
    }

    # Try JSON in code block
    code_block_match = re.search(r'```(?:json)?\s*(\{[\s\S]*?\})\s*```', response)
    json_str = code_block_match.group(1) if code_block_match else None

    # Try raw JSON
    if not json_str:
        brace_match = re.search(r'\{[\s\S]*\}', response)
        json_str = brace_match.group(0) if brace_match else None

    if json_str:
        try:
            parsed = json_module.loads(json_str)
            # Handle both 'candidate_scores' and legacy 'scores' key
            candidate_scores = parsed.get('candidate_scores', parsed.get('scores', []))
            experience_scores = parsed.get('experience_scores', [])

            # Normalize data types
            def normalize_score_entry(entry, int_keys, numeric_keys, text_keys):
                """Convert numeric fields to int/float and list fields to strings."""
                for key in int_keys:
                    if key in entry and entry[key] is not None:
                        entry[key] = int(entry[key])
                for key in numeric_keys:
                    if key in entry and entry[key] is not None:
                        entry[key] = float(entry[key])
                for key in text_keys:
                    if key in entry and isinstance(entry[key], list):
                        entry[key] = '; '.join(str(v) for v in entry[key] if v)
                return entry

            result['candidate_scores'] = [
                normalize_score_entry(s, ['id'], ['alignment', 'schema', 'logic', 'completeness'], ['issues', 'reasoning'])
                for s in candidate_scores
            ]
            result['experience_scores'] = [
                normalize_score_entry(s, ['id'], ['usefulness'], ['reason'])
                for s in experience_scores
            ]
        except (json_module.JSONDecodeError, ValueError, TypeError):
            pass

    return result


def parse_decide_response(response: str, num_groups: int, max_auxiliary: int = 2) -> Dict[str, Any]:
    """
    Parse decide next round strategy response.

    Expected JSON format:
    {
        "analysis": "brief analysis of current state",
        "num_auxiliary_groups": 0|1|2,
        "auxiliary_type": "value_check|count_check|schema_explore|result_verify",
        "suggestions": ["what to check 1", "what to check 2"]
    }

    Args:
        response: Raw LLM response
        num_groups: Total number of groups
        max_auxiliary: Maximum auxiliary groups allowed

    Returns:
        Dict with keys: analysis, auxiliary_groups, auxiliary_types, suggestions
    """
    import json as json_module

    result = {
        'analysis': '',
        'auxiliary_groups': [],
        'auxiliary_types': {},
        'suggestions': [],
    }

    # Try JSON in code block
    code_block_match = re.search(r'```(?:json)?\s*(\{[\s\S]*?\})\s*```', response)
    json_str = code_block_match.group(1) if code_block_match else None

    # Try raw JSON
    if not json_str:
        brace_match = re.search(r'\{[\s\S]*\}', response)
        json_str = brace_match.group(0) if brace_match else None

    if json_str:
        try:
            parsed = json_module.loads(json_str)
            result['analysis'] = parsed.get('analysis', '')
            result['suggestions'] = parsed.get('suggestions', [])

            # Parse auxiliary groups with position-based allocation
            aux_count = parsed.get('num_auxiliary_groups', 0)
            aux_count = min(aux_count, max_auxiliary, num_groups)

            # Parse auxiliary position (A/B/C/D -> 0%/25%/50%/75%)
            aux_position = parsed.get('auxiliary_position', 'A').upper()
            position_map = {'A': 0.0, 'B': 0.25, 'C': 0.5, 'D': 0.75}
            position_ratio = position_map.get(aux_position, 0.0)

            # Calculate start index based on position
            start_idx = int(num_groups * position_ratio)
            # Generate consecutive indices from start position
            result['auxiliary_groups'] = [
                min(start_idx + i, num_groups - 1)
                for i in range(aux_count)
            ]

            # Parse auxiliary type
            aux_type = parsed.get('auxiliary_type', 'value_check')
            for g in result['auxiliary_groups']:
                result['auxiliary_types'][g] = aux_type
        except (json_module.JSONDecodeError, ValueError, TypeError):
            pass

    return result
