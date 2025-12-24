"""
SQL 结构解析模块 - 把 SQL 拆分成各个子句

功能：
    把一条完整的 SQL 拆分成各个组成部分：
    - SELECT 子句：选择哪些列
    - FROM 子句：从哪些表
    - WHERE 子句：过滤条件
    - JOIN 子句：表连接
    - GROUP BY / HAVING / ORDER BY / LIMIT

使用场景：
    1. SQL 结构比较：找出两条 SQL 在哪个子句上不同
    2. 复杂度分析：统计 JOIN 数量、是否有子查询等
    3. 错误定位：判断 SQL 错误发生在哪个子句

示例：
    >>> parser = SQLParser()
    >>> parsed = parser.parse("SELECT name, age FROM users WHERE age > 18 ORDER BY name")
    >>> print(parsed.select_columns)
    ['name', 'age']
    >>> print(parsed.where_clause)
    'age > 18'
    >>> print(parsed.has_aggregation)
    False

注意：
    - 这个模块关注的是 SQL 的「结构」（子句级别）
    - 如果需要提取 SQL 中的「值」（字面值），请使用 value_extraction.py

依赖：
    - sqlglot（推荐）：更准确的解析
    - 如果没有 sqlglot，会回退到 regex 解析（准确度较低）
"""

import re
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass

try:
    import sqlglot
    from sqlglot import exp
    SQLGLOT_AVAILABLE = True
except ImportError:
    SQLGLOT_AVAILABLE = False
    print("Warning: sqlglot not installed. Using regex-based parsing.")


@dataclass
class ParsedSQL:
    """
    Parsed SQL with extracted clauses.
    """
    raw_sql: str
    select_clause: str = ""
    from_clause: str = ""
    where_clause: str = ""
    join_clauses: List[str] = None
    group_by_clause: str = ""
    having_clause: str = ""
    order_by_clause: str = ""
    limit_clause: str = ""
    subqueries: List[str] = None

    # Parsed details
    select_columns: List[str] = None
    from_tables: List[str] = None
    where_conditions: List[str] = None
    join_conditions: List[Dict] = None
    group_by_columns: List[str] = None
    order_by_columns: List[Tuple[str, str]] = None  # (column, direction)

    # Metadata
    has_aggregation: bool = False
    has_distinct: bool = False
    has_subquery: bool = False
    is_valid: bool = True
    parse_error: str = ""

    def __post_init__(self):
        if self.join_clauses is None:
            self.join_clauses = []
        if self.subqueries is None:
            self.subqueries = []
        if self.select_columns is None:
            self.select_columns = []
        if self.from_tables is None:
            self.from_tables = []
        if self.where_conditions is None:
            self.where_conditions = []
        if self.join_conditions is None:
            self.join_conditions = []
        if self.group_by_columns is None:
            self.group_by_columns = []
        if self.order_by_columns is None:
            self.order_by_columns = []


class SQLParser:
    """
    SQL Parser that extracts clauses from SQL queries.
    """

    def __init__(self, dialect: str = "sqlite"):
        self.dialect = dialect

    def parse(self, sql: str) -> ParsedSQL:
        """
        Parse SQL and extract all clauses.

        Args:
            sql: SQL query string

        Returns:
            ParsedSQL object with extracted clauses
        """
        sql = self._normalize_sql(sql)

        if SQLGLOT_AVAILABLE:
            return self._parse_with_sqlglot(sql)
        else:
            return self._parse_with_regex(sql)

    def _normalize_sql(self, sql: str) -> str:
        """Normalize SQL string."""
        # Remove extra whitespace
        sql = re.sub(r'\s+', ' ', sql.strip())
        # Remove comments
        sql = re.sub(r'--.*?$', '', sql, flags=re.MULTILINE)
        sql = re.sub(r'/\*.*?\*/', '', sql, flags=re.DOTALL)
        return sql

    def _parse_with_sqlglot(self, sql: str) -> ParsedSQL:
        """Parse using sqlglot library."""
        result = ParsedSQL(raw_sql=sql)

        try:
            parsed = sqlglot.parse_one(sql, dialect=self.dialect)

            # Extract SELECT clause
            select_expr = parsed.find(exp.Select)
            if select_expr:
                result.select_clause = select_expr.sql(dialect=self.dialect)
                result.select_columns = [
                    col.sql(dialect=self.dialect)
                    for col in select_expr.expressions
                ]
                result.has_distinct = select_expr.args.get('distinct', False)

            # Check for aggregations
            for agg_type in [exp.Count, exp.Sum, exp.Avg, exp.Min, exp.Max]:
                if parsed.find(agg_type):
                    result.has_aggregation = True
                    break

            # Extract FROM clause
            from_expr = parsed.find(exp.From)
            if from_expr:
                result.from_clause = from_expr.sql(dialect=self.dialect)
                result.from_tables = [
                    t.sql(dialect=self.dialect)
                    for t in from_expr.find_all(exp.Table)
                ]

            # Extract JOINs
            for join in parsed.find_all(exp.Join):
                result.join_clauses.append(join.sql(dialect=self.dialect))
                join_info = {
                    'type': join.args.get('kind', 'INNER'),
                    'table': join.this.sql(dialect=self.dialect) if join.this else '',
                    'condition': join.args.get('on', exp.true()).sql(dialect=self.dialect) if join.args.get('on') else ''
                }
                result.join_conditions.append(join_info)

            # Extract WHERE clause
            where_expr = parsed.find(exp.Where)
            if where_expr:
                result.where_clause = where_expr.sql(dialect=self.dialect)
                # Extract individual conditions
                result.where_conditions = self._extract_conditions(where_expr)

            # Extract GROUP BY
            group_expr = parsed.find(exp.Group)
            if group_expr:
                result.group_by_clause = group_expr.sql(dialect=self.dialect)
                result.group_by_columns = [
                    col.sql(dialect=self.dialect)
                    for col in group_expr.expressions
                ]

            # Extract HAVING
            having_expr = parsed.find(exp.Having)
            if having_expr:
                result.having_clause = having_expr.sql(dialect=self.dialect)

            # Extract ORDER BY
            order_expr = parsed.find(exp.Order)
            if order_expr:
                result.order_by_clause = order_expr.sql(dialect=self.dialect)
                for ordered in order_expr.expressions:
                    col = ordered.this.sql(dialect=self.dialect) if ordered.this else ''
                    direction = 'DESC' if ordered.args.get('desc') else 'ASC'
                    result.order_by_columns.append((col, direction))

            # Extract LIMIT
            limit_expr = parsed.find(exp.Limit)
            if limit_expr:
                result.limit_clause = limit_expr.sql(dialect=self.dialect)

            # Check for subqueries
            subqueries = list(parsed.find_all(exp.Subquery))
            if subqueries:
                result.has_subquery = True
                result.subqueries = [sq.sql(dialect=self.dialect) for sq in subqueries]

        except Exception as e:
            result.is_valid = False
            result.parse_error = str(e)
            # Fallback to regex
            return self._parse_with_regex(sql)

        return result

    def _extract_conditions(self, where_expr) -> List[str]:
        """Extract individual WHERE conditions."""
        conditions = []
        try:
            # Find all comparison expressions
            for cond in where_expr.find_all(exp.Predicate):
                conditions.append(cond.sql(dialect=self.dialect))
        except:
            pass
        return conditions

    def _parse_with_regex(self, sql: str) -> ParsedSQL:
        """Fallback regex-based parsing."""
        result = ParsedSQL(raw_sql=sql)
        sql_upper = sql.upper()

        try:
            # SELECT clause
            select_match = re.search(r'SELECT\s+(DISTINCT\s+)?(.*?)\s+FROM', sql, re.IGNORECASE | re.DOTALL)
            if select_match:
                result.has_distinct = bool(select_match.group(1))
                result.select_clause = select_match.group(2).strip()
                result.select_columns = [c.strip() for c in result.select_clause.split(',')]

            # FROM clause (before WHERE/JOIN/GROUP/ORDER)
            from_match = re.search(
                r'FROM\s+(.*?)(?=\s+(?:WHERE|JOIN|LEFT|RIGHT|INNER|OUTER|GROUP|ORDER|LIMIT|$))',
                sql, re.IGNORECASE | re.DOTALL
            )
            if from_match:
                result.from_clause = from_match.group(1).strip()
                # Extract table names
                result.from_tables = re.findall(r'(\w+)(?:\s+(?:AS\s+)?(\w+))?', result.from_clause)

            # JOIN clauses
            join_pattern = r'((?:LEFT|RIGHT|INNER|OUTER|CROSS)?\s*JOIN\s+\w+\s+(?:AS\s+\w+\s+)?ON\s+[^)]+?(?=\s+(?:WHERE|GROUP|ORDER|LIMIT|JOIN|$)))'
            result.join_clauses = re.findall(join_pattern, sql, re.IGNORECASE | re.DOTALL)

            # WHERE clause
            where_match = re.search(
                r'WHERE\s+(.*?)(?=\s+(?:GROUP|ORDER|LIMIT|$))',
                sql, re.IGNORECASE | re.DOTALL
            )
            if where_match:
                result.where_clause = where_match.group(1).strip()

            # GROUP BY clause
            group_match = re.search(
                r'GROUP\s+BY\s+(.*?)(?=\s+(?:HAVING|ORDER|LIMIT|$))',
                sql, re.IGNORECASE | re.DOTALL
            )
            if group_match:
                result.group_by_clause = group_match.group(1).strip()
                result.group_by_columns = [c.strip() for c in result.group_by_clause.split(',')]

            # HAVING clause
            having_match = re.search(
                r'HAVING\s+(.*?)(?=\s+(?:ORDER|LIMIT|$))',
                sql, re.IGNORECASE | re.DOTALL
            )
            if having_match:
                result.having_clause = having_match.group(1).strip()

            # ORDER BY clause
            order_match = re.search(
                r'ORDER\s+BY\s+(.*?)(?=\s+(?:LIMIT|$))',
                sql, re.IGNORECASE | re.DOTALL
            )
            if order_match:
                result.order_by_clause = order_match.group(1).strip()

            # LIMIT clause
            limit_match = re.search(r'LIMIT\s+(\d+)', sql, re.IGNORECASE)
            if limit_match:
                result.limit_clause = limit_match.group(1)

            # Check for aggregations
            result.has_aggregation = bool(re.search(
                r'\b(COUNT|SUM|AVG|MIN|MAX)\s*\(',
                sql, re.IGNORECASE
            ))

            # Check for subqueries
            result.has_subquery = sql_upper.count('SELECT') > 1

        except Exception as e:
            result.is_valid = False
            result.parse_error = str(e)

        return result

    def compare_clauses(self, sql1: str, sql2: str) -> Dict[str, bool]:
        """
        Compare two SQL queries clause by clause.

        Returns dict with clause names as keys and whether they match.
        """
        parsed1 = self.parse(sql1)
        parsed2 = self.parse(sql2)

        return {
            'SELECT': self._clause_equivalent(parsed1.select_clause, parsed2.select_clause),
            'FROM': self._clause_equivalent(parsed1.from_clause, parsed2.from_clause),
            'WHERE': self._clause_equivalent(parsed1.where_clause, parsed2.where_clause),
            'JOIN': self._join_equivalent(parsed1.join_clauses, parsed2.join_clauses),
            'GROUP_BY': self._clause_equivalent(parsed1.group_by_clause, parsed2.group_by_clause),
            'HAVING': self._clause_equivalent(parsed1.having_clause, parsed2.having_clause),
            'ORDER_BY': self._clause_equivalent(parsed1.order_by_clause, parsed2.order_by_clause),
            'LIMIT': self._clause_equivalent(parsed1.limit_clause, parsed2.limit_clause),
        }

    def _clause_equivalent(self, clause1: str, clause2: str) -> bool:
        """Check if two clauses are equivalent (ignoring whitespace/case)."""
        if not clause1 and not clause2:
            return True
        if not clause1 or not clause2:
            return False

        # Normalize for comparison
        norm1 = re.sub(r'\s+', ' ', clause1.upper().strip())
        norm2 = re.sub(r'\s+', ' ', clause2.upper().strip())

        return norm1 == norm2

    def _join_equivalent(self, joins1: List[str], joins2: List[str]) -> bool:
        """Check if join clauses are equivalent."""
        if len(joins1) != len(joins2):
            return False

        norm1 = sorted([re.sub(r'\s+', ' ', j.upper().strip()) for j in joins1])
        norm2 = sorted([re.sub(r'\s+', ' ', j.upper().strip()) for j in joins2])

        return norm1 == norm2


# ==============================================================================
# Utility Functions
# ==============================================================================

def extract_tables(sql: str) -> List[str]:
    """Extract all table names from SQL."""
    parser = SQLParser()
    parsed = parser.parse(sql)
    tables = list(parsed.from_tables)
    for join in parsed.join_conditions:
        if join.get('table'):
            tables.append(join['table'])
    return tables


def extract_columns(sql: str) -> List[str]:
    """Extract all column references from SQL."""
    parser = SQLParser()
    parsed = parser.parse(sql)
    columns = list(parsed.select_columns)
    columns.extend(parsed.group_by_columns)
    for col, _ in parsed.order_by_columns:
        columns.append(col)
    return columns


def has_aggregation(sql: str) -> bool:
    """Check if SQL has aggregation functions."""
    return bool(re.search(r'\b(COUNT|SUM|AVG|MIN|MAX)\s*\(', sql, re.IGNORECASE))


def normalize_sql(sql: str) -> str:
    """Normalize SQL for comparison."""
    sql = re.sub(r'\s+', ' ', sql.strip())
    sql = sql.upper()
    sql = re.sub(r'\s*,\s*', ', ', sql)
    sql = re.sub(r'\s*=\s*', ' = ', sql)
    return sql
