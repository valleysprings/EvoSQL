# DSPy Modules for SQL-R2 Prompt Optimization

This component provides DSPy-based modules for automatic prompt optimization across V1-V3 variants of the SQL Self-Evolve system.

## Directory Structure

```
src/dspy_modules/
├── __init__.py              # Package exports
├── config.py                # DSPy configuration (OpenAI/vLLM)
├── data_loader.py           # Load training data from parquet
├── metrics.py               # SQL evaluation metrics
├── optimize.py              # Main optimization script
├── DSPY_OPTIMIZATION_PLAN.md # Detailed design document
│
├── v1/                      # V1 RSA modules
│   ├── __init__.py
│   └── rsa_aggregator.py    # RSA aggregation module
│
├── v2/                      # V2 Execution-based modules
│   ├── __init__.py
│   ├── elicitor.py          # Initial SQL generation
│   └── aggregator.py        # Execution-aware aggregation
│
└── v3/                      # V3 Skeleton-based modules (fine-grained)
    ├── __init__.py
    ├── scorer.py            # Multi-dimensional SQL scorer
    ├── target_selector.py   # Mutation target selection
    ├── orchestrator.py      # Pipeline coordination
    └── mutators/            # Fine-grained mutation modules
        ├── __init__.py
        ├── select_mutator.py      # SELECT clause
        ├── where_mutator.py       # WHERE clause (data type aware)
        ├── join_mutator.py        # JOIN operations
        ├── group_by_mutator.py    # GROUP BY clause
        ├── aggregation_mutator.py # Aggregate functions
        ├── subquery_mutator.py    # Nested queries
        └── general_mutator.py     # ORDER_BY, LIMIT, HAVING, DISTINCT
```

## Quick Start

### 1. Configure DSPy

```python
from src.dspy_modules import configure_dspy, configure_vllm

# Option 1: Use OpenAI
configure_dspy()  # Uses gpt-4o-mini by default

# Option 2: Use local vLLM
configure_vllm("Qwen/Qwen2.5-7B-Instruct", api_base="http://localhost:8000/v1")
```

### 2. Load Training Data

```python
from src.dspy_modules import load_training_data, split_train_dev

# Load from SQL-R1 training data
examples = load_training_data('data/train.parquet', max_samples=500)
train, dev = split_train_dev(examples)
```

### 3. Use V3 Modules

```python
from src.dspy_modules.v3 import SkeletonScorer, TargetSelector, V3Orchestrator
from src.dspy_modules.v3.mutators import WhereMutator, JoinMutator

# Score SQL quality
scorer = SkeletonScorer()
result = scorer(
    schema="CREATE TABLE users...",
    question="Find all users older than 30",
    sql="SELECT * FROM users WHERE age > '30'"  # Bug: quotes around integer
)
print(f"Confidence: {result.confidence}")
print(f"Issues: {result.issues}")

# Select mutation target
selector = TargetSelector()
target = selector(schema=..., question=..., sql=..., skeleton=..., scores=..., issues=...)
print(f"Target: {target.target}")  # e.g., "WHERE"

# Apply mutation
where_mutator = WhereMutator()
improved = where_mutator(schema=..., question=..., skeleton=..., previous_sql=...)
print(f"Fixed SQL: {improved.improved_sql}")
```

### 4. Run Full Pipeline

```python
from src.dspy_modules.v3 import V3Orchestrator

orchestrator = V3Orchestrator(max_iterations=3)
result = orchestrator(
    schema="CREATE TABLE...",
    question="...",
    initial_sql="...",
    skeleton="SELECT [COLUMNS] FROM [TABLES] WHERE [CONDITIONS]"
)

print(f"Improved SQL: {result['improved_sql']}")
print(f"Iterations: {result['iterations']}")
```

## Optimization

Use `optimize.py` to optimize modules using DSPy optimizers:

```bash
# Optimize V3 scorer
python -m src.dspy_modules.optimize --version v3 --component scorer

# Optimize all V3 mutators
python -m src.dspy_modules.optimize --version v3 --component mutators

# Use local vLLM
python -m src.dspy_modules.optimize --version v3 --vllm-url http://localhost:8000/v1
```

## V3 Fine-grained Role Design

V3 uses 11 specialized mutation targets:

| Target | Module | Focus |
|--------|--------|-------|
| SELECT | SelectMutator | Column selection, aliases, DISTINCT |
| FROM | GeneralMutator | Table selection |
| JOIN | JoinMutator | Join type, ON conditions |
| WHERE | WhereMutator | Filter conditions, data types |
| GROUP_BY | GroupByMutator | Grouping columns |
| HAVING | GeneralMutator | Post-aggregation filtering |
| ORDER_BY | OrderByMutator | Sorting columns and direction |
| LIMIT | LimitMutator | Row limiting |
| AGGREGATION | AggregationMutator | COUNT/SUM/AVG/MAX/MIN |
| DISTINCT | GeneralMutator | Duplicate removal |
| SUBQUERY | SubqueryMutator | Nested queries |

Each mutator is optimized for its specific SQL clause, with specialized signatures and analysis steps.

## Key Features

1. **Multi-dimensional Scoring**: Syntax, Schema, Logic, Completeness
2. **Data Type Awareness**: Handles text vs integer quoting issues
3. **Fine-grained Mutation**: 11 specialized targets instead of generic improvement
4. **DSPy Optimization**: Use BootstrapFewShot/MIPRO to optimize prompts
5. **Complexity-aware**: Can filter by Simple/Moderate/Complex
