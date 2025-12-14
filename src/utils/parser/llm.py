"""
LLM Response Parsing Utilities.

Centralized parsing functions for extracting structured data from LLM responses.
This module handles:
1. SQL extraction from model responses
2. Verifier score/target parsing
3. Think/answer tag extraction
4. Skeleton extraction

Note: This does NOT handle SQL syntax parsing (see rewards/parse.py for that).
"""

import re
from typing import Dict, Any, Optional, Tuple, List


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

    Tries multiple patterns in order:
    1. SQL code block (```sql ... ```)
    2. Generic code block with SELECT (``` SELECT ... ```)
    3. Answer tags (<answer> ... </answer>)
    4. Raw SELECT statement with FROM clause

    Args:
        response: Model response text

    Returns:
        Extracted SQL query string, or empty string if not found
    """
    if not response:
        return ""

    # Try to find SQL in sql code block
    pattern = r"```sql\s*(.*?)\s*```"
    matches = re.findall(pattern, response, re.DOTALL | re.IGNORECASE)
    if matches:
        return matches[-1].strip()

    # Try to find SQL in generic code block
    pattern = r"```\s*(SELECT\s+.*?)\s*```"
    matches = re.findall(pattern, response, re.DOTALL | re.IGNORECASE)
    if matches:
        return matches[-1].strip()

    # Try to find SQL in answer tags
    pattern = r"<answer>\s*(.*?)\s*</answer>"
    matches = re.findall(pattern, response, re.DOTALL | re.IGNORECASE)
    if matches:
        sql = matches[-1].strip()
        # Remove ```sql``` if present inside answer tags
        sql = re.sub(r"```sql\s*", "", sql, flags=re.IGNORECASE)
        sql = re.sub(r"\s*```", "", sql)
        # Check if this looks like valid SQL
        if re.search(r'\bSELECT\b.*\bFROM\b', sql, re.IGNORECASE | re.DOTALL):
            return sql.strip()

    # Fallback: try to find SELECT statement with FROM clause
    pattern = r"(SELECT\s+(?:DISTINCT\s+)?(?:\*|[\w\s,`'\[\]().*]+)\s+FROM\s+.+?)(?:;|$)"
    matches = re.findall(pattern, response, re.DOTALL | re.IGNORECASE)
    if matches:
        sql = matches[-1].strip()
        # Reject natural language patterns
        if not re.search(r'^\d+\.\s', sql, re.MULTILINE) and not re.search(r'^-\s', sql, re.MULTILINE):
            return sql

    # Last resort: any SELECT ... FROM pattern
    pattern = r"(SELECT\s+.+?\s+FROM\s+.+?)(?:;|$)"
    matches = re.findall(pattern, response, re.DOTALL | re.IGNORECASE)
    if matches:
        sql = matches[-1].strip()
        if not re.search(r'^\d+\.\s', sql, re.MULTILINE) and not re.search(r'^-\s', sql, re.MULTILINE):
            return sql

    return ""


def extract_solution(solution_str: str) -> Tuple[Optional[str], Optional[str], str]:
    """
    Extract answer and thinking from model response.

    Supports two formats:
    1. XML format (Qwen-style): <think>...</think><answer>...</answer>
    2. Plain format (OmniSQL-style): plain text with SQL in ```sql``` code blocks

    Args:
        solution_str: Raw response string from the language model

    Returns:
        Tuple of (answer_text, think_text, processed_string)
    """
    # Handle legacy assistant markers
    if "Assistant:" in solution_str:
        processed_str = solution_str.split("Assistant:", 1)[1]
    elif "<|im_start|>assistant" in solution_str:
        processed_str = solution_str.split("<|im_start|>assistant", 1)[1]
    else:
        processed_str = solution_str

    # Check for XML tags
    has_think_tags = '<think>' in processed_str and '</think>' in processed_str
    has_answer_tags = '<answer>' in processed_str and '</answer>' in processed_str

    if has_think_tags or has_answer_tags:
        # XML format
        answer_pattern = r'<answer>(.*?)</answer>'
        matches = list(re.finditer(answer_pattern, processed_str, re.DOTALL))
        think_pattern = r'<think>(.*?)</think>'
        think_matches = list(re.finditer(think_pattern, processed_str, re.DOTALL))

        final_think = think_matches[-1].group(1).strip() if think_matches else None

        if not matches:
            return None, final_think, processed_str

        final_answer = matches[-1].group(1).strip()
        return final_answer, final_think, processed_str
    else:
        # Plain format: Extract SQL from code blocks
        sql_pattern = r'```(?:sql)?\s*(.*?)\s*```'
        sql_matches = list(re.finditer(sql_pattern, processed_str, re.DOTALL))

        if not sql_matches:
            return None, None, processed_str

        sql_code = sql_matches[-1].group(1).strip()
        final_answer = f"```sql\n{sql_code}\n```"

        first_sql_pos = sql_matches[0].start()
        final_think = processed_str[:first_sql_pos].strip() if first_sql_pos > 0 else processed_str

        return final_answer, final_think, processed_str


def parse_sql_from_answer(answer_text: str) -> Optional[str]:
    """
    Parse SQL from extracted answer text.

    Args:
        answer_text: Text extracted from model's <answer> tags

    Returns:
        SQL string, or None if not found
    """
    if not answer_text:
        return None

    sql_pattern = r'```sql(.*?)```'
    matches = list(re.finditer(sql_pattern, answer_text, re.DOTALL))

    if not matches:
        return None

    return matches[-1].group(1).strip()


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
    """Parse JSON data dict into result format."""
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
        'target': None
    }

    # Extract scores
    scores = data.get('scores', {})
    if scores and isinstance(scores, dict):
        result['syntax'] = min(10, max(1, int(scores.get('syntax', 5))))
        result['schema'] = min(10, max(1, int(scores.get('schema', 5))))
        result['logic'] = min(10, max(1, int(scores.get('logic', 5))))
        result['completeness'] = min(10, max(1, int(scores.get('completeness', 5))))
        # Confidence from scores or compute
        if 'confidence' in scores:
            result['confidence'] = min(10, max(1, int(scores['confidence'])))
        else:
            min_score = min(result['syntax'], result['schema'], result['logic'], result['completeness'])
            result['confidence'] = min(min_score, 7) if min_score < 8 else min_score

    # Extract target
    target = str(data.get('target', '')).upper()
    if target:
        # Normalize
        if target in ("GROUP", "GROUPBY"):
            target = "GROUP_BY"
        elif target in ("ORDER", "ORDERBY"):
            target = "ORDER_BY"
        if target in MUTATION_TARGETS:
            result['target'] = target

    # Extract reasoning as issues
    reasoning = data.get('reasoning', '')
    if reasoning:
        result['issues'] = str(reasoning)[:500]  # Truncate long reasoning

    return result


def parse_score_and_target(response: str) -> Dict[str, Any]:
    """
    Parse combined score + target response from verifier.

    Handles various formats:
    - JSON format: {"scores": {...}, "target": "...", "reasoning": "..."}
    - Direct format: "SYNTAX: 8\\n..."
    - Code blocks: "```plaintext\\nSYNTAX: 8\\n...```"
    - Think tags: "<think>...</think>\\nSYNTAX: 8\\n..."
    - Numbered list: "1. **SYNTAX**...- **Score**: 10"
    - Mixed formats

    CONFIDENCE is calculated as min(syntax, schema, logic, completeness),
    capped at 7 if any score < 8.

    Args:
        response: Raw verifier response text

    Returns:
        Dict with keys:
            - syntax, schema, logic, completeness: int (1-10)
            - confidence: int (computed = min of 4 scores, capped at 7 if any < 8)
            - issues: str
            - target: str or None (None means parse failed)
    """
    result = {
        'syntax': 5,
        'schema': 5,
        'logic': 5,
        'completeness': 5,
        'confidence': 5,  # Will be computed
        'issues': '',
        'target': None  # None means parse failed or LLM didn't select valid target
    }

    # FIRST: Try to parse JSON format (from trained critic model)
    json_result = _try_parse_json_format(response)
    if json_result is not None:
        return json_result

    text = response

    # FIRST: Try to find code block containing scores (check FULL response)
    # This must be done before any tag extraction to avoid losing content after </answer>
    code_blocks = re.findall(r'```(?:\w*)?\s*(.*?)\s*```', text, re.DOTALL)
    score_block_found = False
    if code_blocks:
        for block in code_blocks:
            if re.search(r'SYNTAX|TARGET', block, re.IGNORECASE):
                text = block
                score_block_found = True
                break

    # Only if no score block found, try other extraction methods
    if not score_block_found:
        # Extract content from think tags
        think_match = re.search(r'</think>\s*(.*)', text, re.DOTALL | re.IGNORECASE)
        if think_match and think_match.group(1).strip():
            text = think_match.group(1)
        else:
            think_content = re.search(r'<think>(.*?)</think>', text, re.DOTALL | re.IGNORECASE)
            if think_content:
                text = think_content.group(1)
            else:
                unclosed_think = re.search(r'<think>(.*)', text, re.DOTALL | re.IGNORECASE)
                if unclosed_think:
                    text = unclosed_think.group(1)

        # NOTE: We do NOT extract <answer> content for verifier responses
        # because scores/TARGET may be outside the answer tags
        # The <answer> extraction was originally for SQL generation, not verification

    # Remove markdown bold formatting
    text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)

    # Score patterns - note: we no longer parse CONFIDENCE from LLM output
    patterns = {
        'syntax': [r'SYNTAX[:\s]*\[?(\d+)\]?', r'1\.\s*SYNTAX.*?Score[:\s]*(\d+)', r'语法[:\s：]*(\d+)'],
        'schema': [r'SCHEMA[:\s]*\[?(\d+)\]?', r'2\.\s*SCHEMA.*?Score[:\s]*(\d+)', r'模式[:\s：]*(\d+)'],
        'logic': [r'LOGIC[:\s]*\[?(\d+)\]?', r'3\.\s*LOGIC.*?Score[:\s]*(\d+)', r'逻辑[:\s：]*(\d+)'],
        'completeness': [r'COMPLETENESS[:\s]*\[?(\d+)\]?', r'4\.\s*COMPLETENESS.*?Score[:\s]*(\d+)', r'完整性[:\s：]*(\d+)'],
    }

    for key, pattern_list in patterns.items():
        for pattern in pattern_list:
            match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
            if match:
                try:
                    result[key] = min(10, max(1, int(match.group(1))))
                    break
                except ValueError:
                    pass

    # COMPUTE CONFIDENCE: min of 4 scores, capped at 7 if any score < 8
    scores = [result['syntax'], result['schema'], result['logic'], result['completeness']]
    min_score = min(scores)
    # If any score is below 8, cap confidence at 7
    if min_score < 8:
        result['confidence'] = min(min_score, 7)
    else:
        result['confidence'] = min_score

    # Extract issues
    issues_match = re.search(r'ISSUES[:\s]*(.+?)(?:\n|$)', text, re.IGNORECASE)
    if issues_match:
        result['issues'] = issues_match.group(1).strip()

    # Extract target - try multiple patterns in order of specificity
    target_patterns = [
        # Standard format: TARGET: NONE or TARGET: "NONE"
        r'TARGET[:\s]*["\']?(\w+)["\']?',
        # JSON format: "TARGET": "NONE"
        r'"TARGET"[:\s]*"(\w+)"',
        # Prose format: the target is "NONE" (Qwen2.5-Coder style)
        r'(?:the\s+)?target\s+(?:is|should\s+be|would\s+be)[:\s]*["\']?(\w+)["\']?',
        # Mutation format
        r'MUTATION[:\s]*["\']?(\w+)["\']?',
        # Chinese format
        r'目标[:\s：]*["\']?(\w+)["\']?',
    ]

    for pattern in target_patterns:
        target_match = re.search(pattern, text, re.IGNORECASE)
        if target_match:
            target = target_match.group(1).upper()
            # Normalize variations
            if target in ("GROUP", "GROUPBY"):
                target = "GROUP_BY"
            elif target in ("ORDER", "ORDERBY"):
                target = "ORDER_BY"
            # Validate
            if target in MUTATION_TARGETS:
                result['target'] = target
                break

    return result


# =============================================================================
# SKELETON EXTRACTION
# =============================================================================

def extract_skeleton(sql: str) -> str:
    """
    Extract SQL skeleton by replacing literals with placeholders.

    Preserves SQL structure (SELECT, FROM, WHERE, etc.) while
    abstracting away specific values.

    Args:
        sql: SQL query string

    Returns:
        Skeleton string like "SELECT [COLUMNS] FROM [TABLE] WHERE [CONDITIONS]"
    """
    if not sql:
        return ""

    # Normalize whitespace
    sql = ' '.join(sql.split())

    # Replace string literals
    sql = re.sub(r"'[^']*'", "[VALUE]", sql)
    sql = re.sub(r'"[^"]*"', "[VALUE]", sql)

    # Replace numbers
    sql = re.sub(r'\b\d+\.?\d*\b', "[NUM]", sql)

    # Simplify column lists
    sql = re.sub(r'SELECT\s+.+?\s+FROM', 'SELECT [COLUMNS] FROM', sql, flags=re.IGNORECASE)

    # Simplify table references (but keep JOIN structure)
    sql = re.sub(r'FROM\s+\w+', 'FROM [TABLE]', sql, flags=re.IGNORECASE)

    # Simplify WHERE conditions
    sql = re.sub(r'WHERE\s+.+?(?=GROUP|ORDER|LIMIT|HAVING|$)', 'WHERE [CONDITIONS] ', sql, flags=re.IGNORECASE)

    # Simplify GROUP BY
    sql = re.sub(r'GROUP\s+BY\s+.+?(?=ORDER|LIMIT|HAVING|$)', 'GROUP BY [COLUMNS] ', sql, flags=re.IGNORECASE)

    # Simplify ORDER BY
    sql = re.sub(r'ORDER\s+BY\s+.+?(?=LIMIT|$)', 'ORDER BY [COLUMNS] ', sql, flags=re.IGNORECASE)

    # Simplify HAVING
    sql = re.sub(r'HAVING\s+.+?(?=ORDER|LIMIT|$)', 'HAVING [CONDITIONS] ', sql, flags=re.IGNORECASE)

    return sql.strip()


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


def validate_response_structure(response: str) -> Dict[str, bool]:
    """
    Check what structure elements are present in a response.

    Args:
        response: Model response text

    Returns:
        Dict with flags for each structure type found
    """
    return {
        'has_think_tags': '<think>' in response and '</think>' in response,
        'has_answer_tags': '<answer>' in response and '</answer>' in response,
        'has_sql_block': bool(re.search(r'```sql', response, re.IGNORECASE)),
        'has_code_block': '```' in response,
        'has_select': bool(re.search(r'\bSELECT\b', response, re.IGNORECASE)),
    }
