"""
Error Type Definitions for Clause-level SQL Error Detection

This module defines:
1. ErrorType enum: All possible error types organized by clause
2. ClauseError dataclass: Represents a single error
3. DetectionResult dataclass: Full detection output
"""

from enum import Enum
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any


# ==============================================================================
# Error Type Enum
# ==============================================================================

class ClauseType(str, Enum):
    """SQL clause types"""
    SELECT = "SELECT"
    FROM = "FROM"
    WHERE = "WHERE"
    JOIN = "JOIN"
    GROUP_BY = "GROUP_BY"
    ORDER_BY = "ORDER_BY"
    HAVING = "HAVING"
    LIMIT = "LIMIT"
    SUBQUERY = "SUBQUERY"


class ErrorType(str, Enum):
    """
    All possible error types, organized by clause.

    Naming convention: {CLAUSE}_{ERROR_KIND}
    """
    # SELECT errors
    SELECT_WRONG_COLUMNS = "SELECT_WRONG_COLUMNS"           # 选错列
    SELECT_MISSING_COLUMNS = "SELECT_MISSING_COLUMNS"       # 缺少必要列
    SELECT_EXTRA_COLUMNS = "SELECT_EXTRA_COLUMNS"           # 多余列
    SELECT_WRONG_AGGREGATION = "SELECT_WRONG_AGGREGATION"   # 聚合函数错误 (COUNT vs SUM vs AVG)
    SELECT_MISSING_AGGREGATION = "SELECT_MISSING_AGGREGATION"  # 缺少聚合
    SELECT_MISSING_DISTINCT = "SELECT_MISSING_DISTINCT"     # 缺少 DISTINCT
    SELECT_EXTRA_DISTINCT = "SELECT_EXTRA_DISTINCT"         # 多余 DISTINCT
    SELECT_WRONG_ALIAS = "SELECT_WRONG_ALIAS"               # 别名错误

    # FROM errors
    FROM_WRONG_TABLE = "FROM_WRONG_TABLE"                   # 选错表
    FROM_MISSING_TABLE = "FROM_MISSING_TABLE"               # 缺少表
    FROM_EXTRA_TABLE = "FROM_EXTRA_TABLE"                   # 多余表

    # WHERE errors
    WHERE_WRONG_OPERATOR = "WHERE_WRONG_OPERATOR"           # 运算符错误 (> vs >= vs =)
    WHERE_WRONG_VALUE = "WHERE_WRONG_VALUE"                 # 值错误
    WHERE_WRONG_COLUMN = "WHERE_WRONG_COLUMN"               # 列错误
    WHERE_MISSING_CONDITION = "WHERE_MISSING_CONDITION"     # 缺少条件
    WHERE_EXTRA_CONDITION = "WHERE_EXTRA_CONDITION"         # 多余条件
    WHERE_WRONG_LOGIC = "WHERE_WRONG_LOGIC"                 # AND/OR 逻辑错误
    WHERE_WRONG_NULL_CHECK = "WHERE_WRONG_NULL_CHECK"       # NULL 检查错误
    WHERE_WRONG_LIKE_PATTERN = "WHERE_WRONG_LIKE_PATTERN"   # LIKE 模式错误
    WHERE_WRONG_IN_VALUES = "WHERE_WRONG_IN_VALUES"         # IN 值列表错误
    WHERE_WRONG_BETWEEN = "WHERE_WRONG_BETWEEN"             # BETWEEN 范围错误

    # JOIN errors
    JOIN_WRONG_TYPE = "JOIN_WRONG_TYPE"                     # JOIN 类型错误 (INNER vs LEFT vs RIGHT)
    JOIN_WRONG_CONDITION = "JOIN_WRONG_CONDITION"           # JOIN 条件错误
    JOIN_MISSING = "JOIN_MISSING"                           # 缺少 JOIN
    JOIN_EXTRA = "JOIN_EXTRA"                               # 多余 JOIN
    JOIN_WRONG_TABLE = "JOIN_WRONG_TABLE"                   # JOIN 的表错误

    # GROUP BY errors
    GROUP_BY_WRONG_COLUMNS = "GROUP_BY_WRONG_COLUMNS"       # 分组列错误
    GROUP_BY_MISSING = "GROUP_BY_MISSING"                   # 缺少 GROUP BY
    GROUP_BY_EXTRA = "GROUP_BY_EXTRA"                       # 多余 GROUP BY
    GROUP_BY_WRONG_ORDER = "GROUP_BY_WRONG_ORDER"           # 分组顺序错误

    # HAVING errors
    HAVING_WRONG_CONDITION = "HAVING_WRONG_CONDITION"       # HAVING 条件错误
    HAVING_MISSING = "HAVING_MISSING"                       # 缺少 HAVING
    HAVING_EXTRA = "HAVING_EXTRA"                           # 多余 HAVING
    HAVING_WRONG_AGGREGATION = "HAVING_WRONG_AGGREGATION"   # HAVING 聚合错误

    # ORDER BY errors
    ORDER_BY_WRONG_DIRECTION = "ORDER_BY_WRONG_DIRECTION"   # 排序方向错误 (ASC vs DESC)
    ORDER_BY_WRONG_COLUMN = "ORDER_BY_WRONG_COLUMN"         # 排序列错误
    ORDER_BY_MISSING = "ORDER_BY_MISSING"                   # 缺少 ORDER BY
    ORDER_BY_EXTRA = "ORDER_BY_EXTRA"                       # 多余 ORDER BY

    # LIMIT errors
    LIMIT_WRONG_VALUE = "LIMIT_WRONG_VALUE"                 # LIMIT 值错误
    LIMIT_MISSING = "LIMIT_MISSING"                         # 缺少 LIMIT
    LIMIT_EXTRA = "LIMIT_EXTRA"                             # 多余 LIMIT

    # Subquery errors
    SUBQUERY_WRONG = "SUBQUERY_WRONG"                       # 子查询错误
    SUBQUERY_MISSING = "SUBQUERY_MISSING"                   # 缺少子查询
    SUBQUERY_EXTRA = "SUBQUERY_EXTRA"                       # 多余子查询

    # General errors
    SYNTAX_ERROR = "SYNTAX_ERROR"                           # 语法错误
    SCHEMA_ERROR = "SCHEMA_ERROR"                           # Schema 不匹配
    SEMANTIC_ERROR = "SEMANTIC_ERROR"                       # 语义错误
    UNKNOWN = "UNKNOWN"                                     # 未知错误


# Mapping from error type to clause
ERROR_TO_CLAUSE: Dict[ErrorType, ClauseType] = {
    ErrorType.SELECT_WRONG_COLUMNS: ClauseType.SELECT,
    ErrorType.SELECT_MISSING_COLUMNS: ClauseType.SELECT,
    ErrorType.SELECT_EXTRA_COLUMNS: ClauseType.SELECT,
    ErrorType.SELECT_WRONG_AGGREGATION: ClauseType.SELECT,
    ErrorType.SELECT_MISSING_AGGREGATION: ClauseType.SELECT,
    ErrorType.SELECT_MISSING_DISTINCT: ClauseType.SELECT,
    ErrorType.SELECT_EXTRA_DISTINCT: ClauseType.SELECT,
    ErrorType.SELECT_WRONG_ALIAS: ClauseType.SELECT,

    ErrorType.FROM_WRONG_TABLE: ClauseType.FROM,
    ErrorType.FROM_MISSING_TABLE: ClauseType.FROM,
    ErrorType.FROM_EXTRA_TABLE: ClauseType.FROM,

    ErrorType.WHERE_WRONG_OPERATOR: ClauseType.WHERE,
    ErrorType.WHERE_WRONG_VALUE: ClauseType.WHERE,
    ErrorType.WHERE_WRONG_COLUMN: ClauseType.WHERE,
    ErrorType.WHERE_MISSING_CONDITION: ClauseType.WHERE,
    ErrorType.WHERE_EXTRA_CONDITION: ClauseType.WHERE,
    ErrorType.WHERE_WRONG_LOGIC: ClauseType.WHERE,
    ErrorType.WHERE_WRONG_NULL_CHECK: ClauseType.WHERE,
    ErrorType.WHERE_WRONG_LIKE_PATTERN: ClauseType.WHERE,
    ErrorType.WHERE_WRONG_IN_VALUES: ClauseType.WHERE,
    ErrorType.WHERE_WRONG_BETWEEN: ClauseType.WHERE,

    ErrorType.JOIN_WRONG_TYPE: ClauseType.JOIN,
    ErrorType.JOIN_WRONG_CONDITION: ClauseType.JOIN,
    ErrorType.JOIN_MISSING: ClauseType.JOIN,
    ErrorType.JOIN_EXTRA: ClauseType.JOIN,
    ErrorType.JOIN_WRONG_TABLE: ClauseType.JOIN,

    ErrorType.GROUP_BY_WRONG_COLUMNS: ClauseType.GROUP_BY,
    ErrorType.GROUP_BY_MISSING: ClauseType.GROUP_BY,
    ErrorType.GROUP_BY_EXTRA: ClauseType.GROUP_BY,
    ErrorType.GROUP_BY_WRONG_ORDER: ClauseType.GROUP_BY,

    ErrorType.HAVING_WRONG_CONDITION: ClauseType.HAVING,
    ErrorType.HAVING_MISSING: ClauseType.HAVING,
    ErrorType.HAVING_EXTRA: ClauseType.HAVING,
    ErrorType.HAVING_WRONG_AGGREGATION: ClauseType.HAVING,

    ErrorType.ORDER_BY_WRONG_DIRECTION: ClauseType.ORDER_BY,
    ErrorType.ORDER_BY_WRONG_COLUMN: ClauseType.ORDER_BY,
    ErrorType.ORDER_BY_MISSING: ClauseType.ORDER_BY,
    ErrorType.ORDER_BY_EXTRA: ClauseType.ORDER_BY,

    ErrorType.LIMIT_WRONG_VALUE: ClauseType.LIMIT,
    ErrorType.LIMIT_MISSING: ClauseType.LIMIT,
    ErrorType.LIMIT_EXTRA: ClauseType.LIMIT,

    ErrorType.SUBQUERY_WRONG: ClauseType.SUBQUERY,
    ErrorType.SUBQUERY_MISSING: ClauseType.SUBQUERY,
    ErrorType.SUBQUERY_EXTRA: ClauseType.SUBQUERY,
}


# ==============================================================================
# Data Classes
# ==============================================================================

@dataclass
class ClauseError:
    """
    Represents a single clause-level error.

    Attributes:
        clause: Which clause has the error (SELECT, WHERE, etc.)
        error_type: Specific error type
        description: Human-readable description of the error
        original: The original (incorrect) clause text
        suggested: The suggested fix (from gold SQL or generated)
        confidence: Confidence score for this error detection (0-1)
        details: Additional details (e.g., specific column names)
    """
    clause: ClauseType
    error_type: ErrorType
    description: str
    original: str = ""
    suggested: str = ""
    confidence: float = 1.0
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            'clause': self.clause.value,
            'error_type': self.error_type.value,
            'description': self.description,
            'original': self.original,
            'suggested': self.suggested,
            'confidence': self.confidence,
            'details': self.details
        }

    @classmethod
    def from_dict(cls, data: Dict) -> 'ClauseError':
        return cls(
            clause=ClauseType(data['clause']),
            error_type=ErrorType(data['error_type']),
            description=data['description'],
            original=data.get('original', ''),
            suggested=data.get('suggested', ''),
            confidence=data.get('confidence', 1.0),
            details=data.get('details', {})
        )


@dataclass
class DetectionResult:
    """
    Full detection result for a SQL query.

    Attributes:
        is_correct: Whether the SQL is correct (no errors detected)
        clause_errors: List of detected errors
        confidence: Overall confidence in the detection (0-1)
        execution_info: Information from SQL execution (if available)
        raw_response: Raw model response (for debugging)
    """
    is_correct: bool
    clause_errors: List[ClauseError] = field(default_factory=list)
    confidence: float = 1.0
    execution_info: Dict[str, Any] = field(default_factory=dict)
    raw_response: str = ""

    def to_dict(self) -> Dict:
        return {
            'is_correct': self.is_correct,
            'clause_errors': [e.to_dict() for e in self.clause_errors],
            'confidence': self.confidence,
            'execution_info': self.execution_info,
            'raw_response': self.raw_response
        }

    @classmethod
    def from_dict(cls, data: Dict) -> 'DetectionResult':
        return cls(
            is_correct=data['is_correct'],
            clause_errors=[ClauseError.from_dict(e) for e in data.get('clause_errors', [])],
            confidence=data.get('confidence', 1.0),
            execution_info=data.get('execution_info', {}),
            raw_response=data.get('raw_response', '')
        )

    def get_error_clauses(self) -> List[ClauseType]:
        """Get list of clauses that have errors."""
        return list(set(e.clause for e in self.clause_errors))

    def get_errors_by_clause(self, clause: ClauseType) -> List[ClauseError]:
        """Get all errors for a specific clause."""
        return [e for e in self.clause_errors if e.clause == clause]

    def to_repair_prompt(self) -> str:
        """Format errors for repair prompt."""
        if self.is_correct:
            return "No errors detected."

        lines = ["Detected Errors:"]
        for i, error in enumerate(self.clause_errors, 1):
            lines.append(f"  {i}. [{error.clause.value}] {error.error_type.value}")
            lines.append(f"     Description: {error.description}")
            if error.original:
                lines.append(f"     Original: {error.original}")
            if error.suggested:
                lines.append(f"     Suggested: {error.suggested}")

        return "\n".join(lines)


# ==============================================================================
# Utility Functions
# ==============================================================================

def get_clause_for_error(error_type: ErrorType) -> Optional[ClauseType]:
    """Get the clause type for an error type."""
    return ERROR_TO_CLAUSE.get(error_type)


def get_errors_for_clause(clause: ClauseType) -> List[ErrorType]:
    """Get all possible error types for a clause."""
    return [e for e, c in ERROR_TO_CLAUSE.items() if c == clause]


def classify_error_severity(error_type: ErrorType) -> str:
    """
    Classify error severity.

    Returns: 'critical', 'major', 'minor'
    """
    critical_errors = {
        ErrorType.FROM_WRONG_TABLE,
        ErrorType.FROM_MISSING_TABLE,
        ErrorType.JOIN_MISSING,
        ErrorType.SELECT_WRONG_COLUMNS,
        ErrorType.SYNTAX_ERROR,
        ErrorType.SCHEMA_ERROR,
    }

    major_errors = {
        ErrorType.WHERE_WRONG_OPERATOR,
        ErrorType.WHERE_MISSING_CONDITION,
        ErrorType.WHERE_WRONG_LOGIC,
        ErrorType.JOIN_WRONG_CONDITION,
        ErrorType.GROUP_BY_MISSING,
        ErrorType.SELECT_WRONG_AGGREGATION,
    }

    if error_type in critical_errors:
        return 'critical'
    elif error_type in major_errors:
        return 'major'
    else:
        return 'minor'
