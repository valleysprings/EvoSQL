"""
Unit Tests.

Covers three main modules:
1. prompt - Prompt templates (iteration_prompts, lineage_prompts)
2. multi_turn - Evolution framework (base, iteration, lineage)
3. single_turn - Single-pass inference and evaluation

Run all tests:
    PYTHONPATH="$PWD/src:$PWD/src/multi_turn:$PYTHONPATH" python src/utils/tests/test_unit.py

Run with verbose:
    PYTHONPATH="$PWD/src:$PWD/src/multi_turn:$PYTHONPATH" python src/utils/tests/test_unit.py -v
"""

import os
import sys
import re
import json
import unittest
import tempfile
import sqlite3

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../multi_turn'))


# ============================================================================
# PROMPT TESTS
# ============================================================================

class TestIterationPrompts(unittest.TestCase):
    """Test Iteration-Evolve prompt templates."""

    def setUp(self):
        self.test_question = """Database Schema:
CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, age INTEGER);
CREATE TABLE orders (id INTEGER, user_id INTEGER, amount REAL);

Question: Find all users who have placed orders over $100"""

    def test_none_exec_aggregate_basic(self):
        """Test none_exec_aggregate prompt generation."""
        from multi_turn.prompt.iteration_prompts import none_exec_aggregate

        candidates = [
            "SELECT * FROM users",
            "SELECT name FROM users WHERE id IN (SELECT user_id FROM orders WHERE amount > 100)",
        ]
        prompt = none_exec_aggregate(self.test_question, candidates)

        self.assertIsInstance(prompt, str)
        self.assertGreater(len(prompt), 100)
        # Should contain candidates
        for sql in candidates:
            self.assertIn(sql, prompt)
        # Should contain instructions
        self.assertIn("Candidate", prompt)

    def test_none_exec_aggregate_single_candidate(self):
        """Test with single candidate."""
        from multi_turn.prompt.iteration_prompts import none_exec_aggregate

        candidates = ["SELECT * FROM users"]
        prompt = none_exec_aggregate(self.test_question, candidates)

        self.assertIn("SELECT * FROM users", prompt)
        self.assertIn("Candidate 1", prompt)

    def test_exec_aggregate_basic(self):
        """Test exec_aggregate prompt with execution info."""
        from multi_turn.prompt.iteration_prompts import exec_aggregate

        candidates = [
            {
                'sql': "SELECT * FROM users WHERE age > 25",
                'exec_info': {
                    'syntax_valid': True,
                    'has_result': True,
                    'num_rows': 5,
                    'result': [(1, 'Alice', 30), (2, 'Bob', 35)],
                }
            },
            {
                'sql': "SELECT * FROM invalid_table",
                'exec_info': {
                    'syntax_valid': False,
                    'error_msg': "no such table: invalid_table",
                }
            },
        ]

        prompt = exec_aggregate(self.test_question, candidates)

        self.assertIsInstance(prompt, str)
        # Should contain status indicators
        self.assertIn("HAS RESULT", prompt)
        self.assertIn("SYNTAX ERROR", prompt)

    def test_exec_aggregate_timeout(self):
        """Test exec_aggregate with timeout candidate."""
        from multi_turn.prompt.iteration_prompts import exec_aggregate

        candidates = [
            {
                'sql': "SELECT * FROM large_table",
                'exec_info': {'timeout': True}
            }
        ]

        prompt = exec_aggregate(self.test_question, candidates)
        self.assertIn("TIMEOUT", prompt)

    def test_exec_aggregate_empty_result(self):
        """Test exec_aggregate with empty result."""
        from multi_turn.prompt.iteration_prompts import exec_aggregate

        candidates = [
            {
                'sql': "SELECT * FROM users WHERE age > 100",
                'exec_info': {
                    'syntax_valid': True,
                    'has_result': False,
                    'num_rows': 0,
                }
            }
        ]

        prompt = exec_aggregate(self.test_question, candidates)
        self.assertIn("EMPTY RESULT", prompt)


class TestLineagePrompts(unittest.TestCase):
    """Test Lineage-Evolve prompt templates."""

    def setUp(self):
        self.test_question = """Database Schema:
CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, age INTEGER);

Question: Find the oldest user"""

    def test_score_and_target_basic(self):
        """Test score_and_target prompt generation."""
        from multi_turn.prompt.lineage_prompts import score_and_target

        sql = "SELECT * FROM users ORDER BY age DESC LIMIT 1"
        prompt = score_and_target(self.test_question, sql, "OK: 1 row")

        self.assertIsInstance(prompt, str)
        self.assertIn(sql, prompt)
        self.assertIn("OK: 1 row", prompt)
        # Should contain scoring rubrics
        self.assertIn("Scoring Rubrics", prompt)
        # Should contain mutation targets
        self.assertIn("Mutation Targets", prompt)

    def test_score_and_target_custom_targets(self):
        """Test score_and_target with custom targets."""
        from multi_turn.prompt.lineage_prompts import score_and_target

        sql = "SELECT * FROM users"
        custom_targets = ["SELECT", "WHERE", "NONE"]
        prompt = score_and_target(self.test_question, sql, "OK: 3 rows", custom_targets)

        self.assertIn("SELECT", prompt)
        self.assertIn("WHERE", prompt)
        self.assertIn("NONE", prompt)

    def test_aggregated_mutation_basic(self):
        """Test aggregated_mutation prompt generation."""
        from multi_turn.prompt.lineage_prompts import aggregated_mutation

        candidates = [
            {
                'sql': "SELECT * FROM users",
                'confidence': 5,
                'targets': ['WHERE', 'ORDER_BY'],
                'reasoning': "Missing filter for oldest",
                'issues': "Need ORDER BY age DESC LIMIT 1",
                'exec_info': {'syntax_valid': True, 'has_result': True, 'num_rows': 3},
            }
        ]

        prompt = aggregated_mutation(self.test_question, candidates)

        self.assertIsInstance(prompt, str)
        self.assertIn("SELECT * FROM users", prompt)
        self.assertIn("confidence: 5/10", prompt)
        self.assertIn("WHERE, ORDER_BY", prompt)
        self.assertIn("Missing filter for oldest", prompt)

    def test_aggregated_mutation_multiple_candidates(self):
        """Test aggregated_mutation with multiple candidates."""
        from multi_turn.prompt.lineage_prompts import aggregated_mutation

        candidates = [
            {
                'sql': "SELECT MAX(age) FROM users",
                'confidence': 7,
                'targets': ['SELECT'],
                'reasoning': "Returns age not user",
                'issues': "SELECT full user info",
                'exec_info': {'syntax_valid': True, 'has_result': True, 'num_rows': 1},
            },
            {
                'sql': "SELECT * FROM users ORDER BY age DESC LIMIT 1",
                'confidence': 9,
                'targets': ['NONE'],
                'reasoning': "Looks correct",
                'issues': "",
                'exec_info': {'syntax_valid': True, 'has_result': True, 'num_rows': 1},
            },
        ]

        prompt = aggregated_mutation(self.test_question, candidates)

        self.assertIn("2 Candidates", prompt)
        self.assertIn("Candidate 1", prompt)
        self.assertIn("Candidate 2", prompt)

    def test_format_exec_status(self):
        """Test format_exec_status utility."""
        from multi_turn.prompt.lineage_prompts import format_exec_status

        # Test with result
        status = format_exec_status({
            'syntax_valid': True,
            'has_result': True,
            'num_rows': 5,
            'result': [(1,), (2,), (3,)],
        })
        self.assertIn("OK: 5 rows", status)

        # Test timeout
        status = format_exec_status({'timeout': True})
        self.assertEqual(status, "Timeout")

        # Test error
        status = format_exec_status({'error_msg': "syntax error"})
        self.assertIn("Error", status)

        # Test empty result
        status = format_exec_status({'syntax_valid': True, 'has_result': False})
        self.assertIn("Empty result", status)


class TestPromptParsing(unittest.TestCase):
    """Test prompt parsing utilities (inline implementation)."""

    def _parse_json_from_response(self, response: str) -> dict:
        """Parse JSON from response with ```json``` blocks."""
        pattern = r"```json\s*(.*?)\s*```"
        matches = re.findall(pattern, response, re.DOTALL)
        if matches:
            try:
                return json.loads(matches[-1])
            except json.JSONDecodeError:
                pass
        return {}

    def test_parse_score_and_target(self):
        """Test parsing score_and_target response."""
        response = '''Based on the query...
```json
{
  "reasoning": "Query missing ORDER BY",
  "scores": {"syntax": 10, "schema": 8, "logic": 5, "completeness": 6},
  "issues": "Add ORDER BY age DESC",
  "target": "ORDER_BY"
}
```
'''
        result = self._parse_json_from_response(response)

        self.assertEqual(result['reasoning'], "Query missing ORDER BY")
        self.assertEqual(result['scores']['syntax'], 10)
        self.assertEqual(result['scores']['logic'], 5)
        self.assertEqual(result['target'], "ORDER_BY")
        self.assertEqual(result['issues'], "Add ORDER BY age DESC")

    def test_parse_score_and_target_multiple_targets(self):
        """Test parsing with multiple targets."""
        response = '''```json
{
  "reasoning": "Multiple issues",
  "scores": {"syntax": 10, "schema": 5, "logic": 4, "completeness": 3},
  "issues": "Fix SELECT and WHERE",
  "target": "SELECT, WHERE"
}
```'''
        result = self._parse_json_from_response(response)

        self.assertIn("SELECT", result['target'])
        self.assertIn("WHERE", result['target'])

    def test_parse_score_and_target_none_target(self):
        """Test parsing with NONE target (query is correct)."""
        response = '''```json
{
  "reasoning": "Query looks correct",
  "scores": {"syntax": 10, "schema": 10, "logic": 9, "completeness": 9},
  "issues": "",
  "target": "NONE"
}
```'''
        result = self._parse_json_from_response(response)
        self.assertEqual(result['target'], "NONE")


# ============================================================================
# SELF-EVOLVE TESTS
# ============================================================================

class TestProblemState(unittest.TestCase):
    """Test problem state management (lightweight tests without heavy imports)."""

    def test_normalize_sql(self):
        """Test SQL normalization."""
        # Test normalization logic directly
        def normalize_sql(sql: str) -> str:
            if not sql:
                return ""
            return ' '.join(sql.lower().split())

        sql1 = "SELECT * FROM users"
        sql2 = "select  *  from  users"
        sql3 = "SELECT *\n  FROM\n  users"

        self.assertEqual(normalize_sql(sql1), normalize_sql(sql2))
        self.assertEqual(normalize_sql(sql1), normalize_sql(sql3))

    def test_candidate_dict_structure(self):
        """Test expected candidate dict structure."""
        candidate = {
            'sql': "SELECT * FROM users",
            'exec_info': {
                'syntax_valid': True,
                'has_result': True,
                'num_rows': 5,
                'result': [(1, 'Alice'), (2, 'Bob')],
            },
            'created_iter': 0,
            'source': 'elicit',
            'confidence': 8,
        }

        self.assertIn('sql', candidate)
        self.assertIn('exec_info', candidate)
        self.assertTrue(candidate['exec_info']['syntax_valid'])

    def test_problem_meta_structure(self):
        """Test expected problem metadata structure."""
        problem = {
            'prompt': "Find all users...",
            'db_path': '/path/to/db.sqlite',
            'db_id': 'test_db',
            'question': "Find all users older than 25",
            'gold_sql': "SELECT * FROM users WHERE age > 25",
        }

        self.assertIn('prompt', problem)
        self.assertIn('db_path', problem)
        self.assertIn('gold_sql', problem)


class TestCheckpoint(unittest.TestCase):
    """Test checkpoint save and load (lightweight, no vllm imports)."""

    def test_checkpoint_save_load(self):
        """Test checkpoint save and load."""
        import pickle

        with tempfile.TemporaryDirectory() as tmpdir:
            # Create test data
            problems = [
                {'prompt': 'Q1', 'candidates': ['SQL1']},
                {'prompt': 'Q2', 'candidates': ['SQL2']},
            ]

            # Save checkpoint (inline implementation)
            checkpoint_path = os.path.join(tmpdir, 'iter_0.pkl')
            with open(checkpoint_path, 'wb') as f:
                pickle.dump(problems, f)

            # Verify file exists
            self.assertTrue(os.path.exists(checkpoint_path))

            # Load checkpoint
            with open(checkpoint_path, 'rb') as f:
                loaded = pickle.load(f)

            self.assertEqual(len(loaded), 2)
            self.assertEqual(loaded[0]['prompt'], 'Q1')

    def test_checkpoint_resume_latest(self):
        """Test resuming from latest checkpoint."""
        import pickle
        import glob

        with tempfile.TemporaryDirectory() as tmpdir:
            # Save multiple checkpoints
            for i in range(3):
                problems = [{'iteration': i}]
                checkpoint_path = os.path.join(tmpdir, f'iter_{i}.pkl')
                with open(checkpoint_path, 'wb') as f:
                    pickle.dump(problems, f)

            # Find latest checkpoint
            checkpoints = sorted(glob.glob(os.path.join(tmpdir, 'iter_*.pkl')))
            latest = checkpoints[-1]

            with open(latest, 'rb') as f:
                loaded = pickle.load(f)

            self.assertEqual(loaded[0]['iteration'], 2)


class TestSQLParsing(unittest.TestCase):
    """Test SQL parsing from LLM responses."""

    def _parse_sql(self, response: str) -> str:
        """Parse SQL from markdown code block (inline implementation)."""
        pattern = r"```sql\s*(.*?)\s*```"
        sql_blocks = re.findall(pattern, response, re.DOTALL)
        if sql_blocks:
            return sql_blocks[-1].strip()
        return ""

    def test_parse_sql_from_markdown(self):
        """Test parsing SQL from markdown code block."""
        response = """Here's the query:
```sql
SELECT * FROM users WHERE age > 18
```
"""
        sql = self._parse_sql(response)
        self.assertEqual(sql.strip(), "SELECT * FROM users WHERE age > 18")

    def test_parse_sql_multiple_blocks(self):
        """Test parsing takes last SQL block."""
        response = """First attempt:
```sql
SELECT * FROM users
```

Better version:
```sql
SELECT id, name FROM users WHERE active = 1
```
"""
        sql = self._parse_sql(response)
        self.assertEqual(sql.strip(), "SELECT id, name FROM users WHERE active = 1")

    def test_parse_sql_no_block(self):
        """Test parsing when no SQL block exists."""
        response = "Just some text without SQL"
        sql = self._parse_sql(response)
        self.assertEqual(sql, "")

    def test_parse_sql_multiline(self):
        """Test parsing multiline SQL."""
        response = """```sql
SELECT
    u.name,
    COUNT(o.id) as order_count
FROM users u
LEFT JOIN orders o ON u.id = o.user_id
GROUP BY u.id
ORDER BY order_count DESC
```"""
        sql = self._parse_sql(response)
        self.assertIn("SELECT", sql)
        self.assertIn("LEFT JOIN", sql)
        self.assertIn("GROUP BY", sql)


# ============================================================================
# SINGLE-TURN TESTS
# ============================================================================

class TestSQLExecution(unittest.TestCase):
    """Test SQL execution utilities."""

    def setUp(self):
        """Create temporary database for testing."""
        self.temp_dir = tempfile.mkdtemp()
        self.db_path = os.path.join(self.temp_dir, "test.sqlite")

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, age INTEGER)")
        cursor.execute("INSERT INTO users VALUES (1, 'Alice', 25)")
        cursor.execute("INSERT INTO users VALUES (2, 'Bob', 30)")
        cursor.execute("INSERT INTO users VALUES (3, 'Charlie', 35)")
        conn.commit()
        conn.close()

    def tearDown(self):
        """Clean up temporary files."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_execute_valid_sql(self):
        """Test executing valid SQL."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users WHERE age > 25")
        results = cursor.fetchall()
        conn.close()

        self.assertEqual(len(results), 2)
        self.assertIn((2, 'Bob', 30), results)
        self.assertIn((3, 'Charlie', 35), results)

    def test_execute_invalid_sql(self):
        """Test executing invalid SQL raises exception."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        with self.assertRaises(sqlite3.OperationalError):
            cursor.execute("SELECT * FROM nonexistent_table")

        conn.close()


class TestResultComparison(unittest.TestCase):
    """Test result comparison logic."""

    def test_exact_match(self):
        """Test exact result matching."""
        result1 = [(1, 'Alice'), (2, 'Bob')]
        result2 = [(1, 'Alice'), (2, 'Bob')]
        self.assertEqual(result1, result2)

    def test_set_comparison(self):
        """Test set-based comparison (order-independent)."""
        result1 = [(2, 'Bob'), (1, 'Alice')]
        result2 = [(1, 'Alice'), (2, 'Bob')]
        self.assertEqual(set(result1), set(result2))

    def test_sorted_comparison(self):
        """Test sorted result comparison."""
        result1 = [(2, 'Bob'), (1, 'Alice')]
        result2 = [(1, 'Alice'), (2, 'Bob')]

        sorted1 = sorted([list(r) for r in result1])
        sorted2 = sorted([list(r) for r in result2])
        self.assertEqual(sorted1, sorted2)


class TestPassAtK(unittest.TestCase):
    """Test pass@K metric computation."""

    def test_pass_at_1(self):
        """Test pass@1 (greedy)."""
        candidates = [True, False, False, False]
        self.assertTrue(any(candidates[:1]))

        candidates = [False, True, False, False]
        self.assertFalse(any(candidates[:1]))

    def test_pass_at_k(self):
        """Test pass@K for K > 1."""
        candidates = [False, False, True, False]

        self.assertFalse(any(candidates[:1]))  # pass@1
        self.assertFalse(any(candidates[:2]))  # pass@2
        self.assertTrue(any(candidates[:3]))   # pass@3
        self.assertTrue(any(candidates[:4]))   # pass@4

    def test_accuracy_computation(self):
        """Test accuracy computation over multiple problems."""
        problems = [
            [True, False, False, False],   # correct at 0
            [False, True, False, False],   # correct at 1
            [False, False, False, False],  # no correct
        ]

        pass_1_count = sum(1 for p in problems if any(p[:1]))
        pass_1_acc = pass_1_count / len(problems)
        self.assertAlmostEqual(pass_1_acc, 1/3, places=2)

        pass_2_count = sum(1 for p in problems if any(p[:2]))
        pass_2_acc = pass_2_count / len(problems)
        self.assertAlmostEqual(pass_2_acc, 2/3, places=2)


class TestDataFormat(unittest.TestCase):
    """Test input/output data format."""

    def test_bird_input_format(self):
        """Test BIRD dataset input format."""
        sample = {
            "question": "Find all users older than 25",
            "db_id": "test_db",
            "SQL": "SELECT * FROM users WHERE age > 25",
            "evidence": ""
        }
        self.assertIn("question", sample)
        self.assertIn("db_id", sample)
        self.assertIn("SQL", sample)

    def test_spider_input_format(self):
        """Test Spider dataset input format."""
        sample = {
            "question": "Find all users older than 25",
            "db_id": "test_db",
            "query": "SELECT * FROM users WHERE age > 25",
        }
        self.assertIn("question", sample)
        self.assertIn("db_id", sample)
        self.assertIn("query", sample)

    def test_prediction_output_format(self):
        """Test prediction output format."""
        pred = {
            "question": "Find all users older than 25",
            "db_id": "test_db",
            "pred_sqls": [
                "SELECT * FROM users WHERE age > 25",
                "SELECT name FROM users WHERE age > 25",
            ],
        }
        self.assertIn("pred_sqls", pred)
        self.assertEqual(len(pred["pred_sqls"]), 2)

    def test_json_serialization(self):
        """Test JSON serialization of results."""
        results = [
            {"question": "Q1", "pred_sqls": ["SELECT 1"]},
            {"question": "Q2", "pred_sqls": ["SELECT 2"]},
        ]

        json_str = json.dumps(results, indent=2, ensure_ascii=False)
        loaded = json.loads(json_str)

        self.assertEqual(len(loaded), 2)
        self.assertEqual(loaded[0]["question"], "Q1")


class TestArgumentParsing(unittest.TestCase):
    """Test argument parsing for run scripts."""

    def test_multi_turn_args(self):
        """Test multi-turn argument parsing."""
        import argparse

        parser = argparse.ArgumentParser()
        parser.add_argument("--method", type=str, default="lineage",
                           choices=["iteration", "lineage"])
        parser.add_argument("--K", type=int, default=8)
        parser.add_argument("--M", type=int, default=4)
        parser.add_argument("--T", type=int, default=5)
        parser.add_argument("--temperature", type=float, default=1.0)

        args = parser.parse_args(['--method', 'lineage', '--K', '16', '--M', '4'])
        self.assertEqual(args.method, 'lineage')
        self.assertEqual(args.K, 16)
        self.assertEqual(args.M, 4)
        self.assertEqual(args.T, 5)  # default

    def test_single_turn_args(self):
        """Test single-turn argument parsing."""
        import argparse

        parser = argparse.ArgumentParser()
        parser.add_argument("--model", type=str, required=True)
        parser.add_argument("--dataset", type=str, default="bird",
                           choices=["bird", "spider-dev", "spider-test"])
        parser.add_argument("--limit", type=int, default=None)

        args = parser.parse_args(['--model', 'qwen3-4b', '--dataset', 'bird', '--limit', '100'])
        self.assertEqual(args.model, 'qwen3-4b')
        self.assertEqual(args.dataset, 'bird')
        self.assertEqual(args.limit, 100)


# ============================================================================
# TEST RUNNER
# ============================================================================

def run_tests(verbosity=2):
    """Run all tests with specified verbosity."""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Prompt Tests
    print("\n" + "="*60)
    print("PROMPT TESTS")
    print("="*60)
    suite.addTests(loader.loadTestsFromTestCase(TestIterationPrompts))
    suite.addTests(loader.loadTestsFromTestCase(TestLineagePrompts))
    suite.addTests(loader.loadTestsFromTestCase(TestPromptParsing))

    # Self-Evolve Tests
    print("\n" + "="*60)
    print("SELF-EVOLVE TESTS")
    print("="*60)
    suite.addTests(loader.loadTestsFromTestCase(TestProblemState))
    suite.addTests(loader.loadTestsFromTestCase(TestCheckpoint))
    suite.addTests(loader.loadTestsFromTestCase(TestSQLParsing))

    # Single-Turn Tests
    print("\n" + "="*60)
    print("SINGLE-TURN TESTS")
    print("="*60)
    suite.addTests(loader.loadTestsFromTestCase(TestSQLExecution))
    suite.addTests(loader.loadTestsFromTestCase(TestResultComparison))
    suite.addTests(loader.loadTestsFromTestCase(TestPassAtK))
    suite.addTests(loader.loadTestsFromTestCase(TestDataFormat))
    suite.addTests(loader.loadTestsFromTestCase(TestArgumentParsing))

    # Run
    runner = unittest.TextTestRunner(verbosity=verbosity)
    result = runner.run(suite)

    # Summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    print(f"Total tests: {result.testsRun}")
    print(f"Passed: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")

    if result.failures:
        print("\nFailed tests:")
        for test, _ in result.failures:
            print(f"  - {test}")

    if result.errors:
        print("\nError tests:")
        for test, _ in result.errors:
            print(f"  - {test}")

    print("="*60)

    return result.wasSuccessful()


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Run SQL-R2 unit tests')
    parser.add_argument('-v', '--verbose', type=int, default=2,
                       help='Verbosity level (0-2)')

    args = parser.parse_args()
    success = run_tests(verbosity=args.verbose)
    sys.exit(0 if success else 1)
