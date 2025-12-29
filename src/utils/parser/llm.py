"""
LLM Response Parsing Utilities.

Centralized parsing functions for extracting structured data from LLM responses.
This module handles:
1. SQL extraction from model responses
2. Verifier score/target parsing
"""

import re
from typing import Dict, Any, Optional, List


# =============================================================================
# MUTATION TARGETS (shared constant)
# =============================================================================

MUTATION_TARGETS = [
    "SELECT", "FROM", "JOIN", "WHERE", "GROUP_BY", "HAVING",
    "ORDER_BY", "LIMIT", "AGGREGATION", "DISTINCT", "SUBQUERY", "NONE"
]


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

    # Also try generic code block with SELECT
    pattern = r"```\s*(SELECT\s+.*?)\s*```"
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
        if re.search(r'\bSELECT\b.*\bFROM\b', sql, re.IGNORECASE | re.DOTALL):
            return sql.strip()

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

def _try_parse_json_format(response: str) -> Optional[Dict[str, Any]]:
    """
    Try to parse JSON format output from trained critic model.

    Expected JSON format:
    {
        "scores": {"syntax": 10, "schema": 10, "logic": 4, "completeness": 6, "confidence": 4},
        "target": "WHERE",
        "reasoning": "..."
    }

    Returns:
        Parsed result dict if successful, None otherwise
    """
    import json as json_module

    # Try to find JSON in response - handle nested objects
    # Pattern 1: JSON in code block
    code_block_match = re.search(r'```(?:json)?\s*(\{[\s\S]*?\})\s*```', response)
    if code_block_match:
        try:
            data = json_module.loads(code_block_match.group(1))
            result = _parse_json_data(data)
            if result:
                return result
        except (json_module.JSONDecodeError, ValueError, TypeError):
            pass

    # Pattern 2: Find JSON object with nested braces
    # Look for { ... "scores": { ... } ... } or { ... "target": ... }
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
                    result = _parse_json_data(data)
                    if result:
                        return result
                except (json_module.JSONDecodeError, ValueError, TypeError):
                    pass
                start_idx = -1

    return None


def _parse_json_data(data: Dict) -> Optional[Dict[str, Any]]:
    """
    Parse JSON data dict into result format.

    Expected JSON format:
    {
        "reasoning": "<step-by-step analysis>",
        "scores": {"syntax": 0-10, "schema": 0-10, "logic": 0-10, "completeness": 0-10},
        "issues": "<specific issues found>",
        "target": "<mutation target>" or ["TARGET1", "TARGET2"] (supports multiple),
        "verification_sqls": [{"purpose": "...", "sql": "..."}] or null
    }

    CONFIDENCE = weighted average of scores
    """
    if not isinstance(data, dict):
        return None

    # Check if it has expected keys
    if 'scores' not in data and 'target' not in data:
        return None

    result = {
        'syntax': 5,
        'schema': 5,
        'logic': 5,
        'completeness': 5,
        'confidence': 5,
        'issues': '',
        'reasoning': '',  # Store detector's reasoning chain
        'target': None,
        'targets': [],  # Support multiple targets
        'verification_sqls': [],  # Verification SQLs from critic
    }

    # Extract scores
    scores = data.get('scores', {})
    if scores and isinstance(scores, dict):
        result['syntax'] = min(10, max(0, int(scores.get('syntax', 5))))
        result['schema'] = min(10, max(0, int(scores.get('schema', 5))))
        result['logic'] = min(10, max(0, int(scores.get('logic', 5))))
        result['completeness'] = min(10, max(0, int(scores.get('completeness', 5))))

        # CONFIDENCE = min(syntax, avg(schema, logic, completeness))
        # Syntax is the foundation - if syntax is wrong, nothing else matters
        other_avg = (result['schema'] + result['logic'] + result['completeness']) / 3
        result['confidence'] = int(round(min(result['syntax'], other_avg)))

    # Extract target(s) - support both single string and list
    raw_target = data.get('target', data.get('targets', ''))
    targets = []

    if isinstance(raw_target, list):
        # Multiple targets provided as list
        for t in raw_target:
            t = _normalize_target(str(t).upper())
            if t and t in MUTATION_TARGETS:
                targets.append(t)
    elif isinstance(raw_target, str):
        # Single target or comma-separated
        for t in raw_target.replace(',', ' ').split():
            t = _normalize_target(t.upper())
            if t and t in MUTATION_TARGETS:
                targets.append(t)

    # Remove duplicates while preserving order
    seen = set()
    unique_targets = []
    for t in targets:
        if t not in seen:
            seen.add(t)
            unique_targets.append(t)

    result['targets'] = unique_targets
    # For backward compatibility, set 'target' to first target or None
    result['target'] = unique_targets[0] if unique_targets else None

    # Extract issues (specific problems found)
    issues = data.get('issues', '')
    if issues and str(issues).lower() != 'none':
        result['issues'] = str(issues)

    # Extract reasoning (detector's analysis chain) - important for aggregation prompt
    reasoning = data.get('reasoning', '')
    if reasoning:
        result['reasoning'] = str(reasoning)[:2000]  # Keep more for aggregation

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
    return target


def parse_score_and_target(response: str) -> Dict[str, Any]:
    """
    Parse JSON format score + target response from detector/critic model.

    Expected JSON format:
    {
        "reasoning": "<step-by-step analysis>",
        "scores": {"syntax": 0-10, "schema": 0-10, "logic": 0-10, "completeness": 0-10},
        "issues": "<specific issues found>",
        "target": "<mutation target>"
    }

    CONFIDENCE = min(syntax, schema, logic, completeness)

    Args:
        response: Raw detector response text (should contain JSON)

    Returns:
        Dict with keys:
            - syntax, schema, logic, completeness: int (0-10)
            - confidence: int (computed = min of 4 scores)
            - issues: str
            - reasoning: str (detector's analysis chain)
            - target: str or None (None means parse failed)
    """
    # Default result for parse failures
    result = {
        'syntax': 0,
        'schema': 0,
        'logic': 0,
        'completeness': 0,
        'confidence': 0,
        'issues': 'Parse failed',
        'reasoning': '',
        'target': None
    }

    # Try to parse JSON format
    json_result = _try_parse_json_format(response)
    if json_result is not None:
        return json_result

    # JSON parse failed - return default with confidence=0
    return result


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

def get_exec_status_string(exec_info: Dict[str, Any]) -> str:
    """
    Convert execution info to human-readable string.

    Args:
        exec_info: Execution result dict

    Returns:
        Status string like "Success: 10 rows" or "Error: syntax error"
    """
    if not exec_info:
        return "Not executed"
    if exec_info.get('timeout', False):
        return "Timeout"
    if exec_info.get('error_msg'):
        return f"Error: {exec_info['error_msg'][:50]}"
    if exec_info.get('syntax_valid', False):
        if exec_info.get('has_result', False):
            return f"Success: {exec_info.get('num_rows', 0)} rows"
        return "Valid but no result"
    return "Invalid SQL"
