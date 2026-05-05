"""
Unit Tests.

Covers four main modules:
1. prompt - Prompt templates (critic, generator, system)
2. multi_turn - Evolution framework (base, self-evolve, co-evolve)
3. single_turn - Single-pass inference and evaluation
4. early_stop - Three-level early stopping policy

Run all tests:
    PYTHONPATH="$PWD/src:$PYTHONPATH" python src/utils/eval/test_unit.py

Run with verbose:
    PYTHONPATH="$PWD/src:$PYTHONPATH" python src/utils/eval/test_unit.py -v
"""

import os
import sys
import re
import json
import unittest
import tempfile
import sqlite3

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))  # src/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../multi_turn'))


# ============================================================================
# PROMPT TESTS
# ============================================================================

class TestIterationPrompts(unittest.TestCase):
    """Test self-evolve prompt templates."""

    def setUp(self):
        self.test_question = """Database Schema:
CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, age INTEGER);
CREATE TABLE orders (id INTEGER, user_id INTEGER, amount REAL);

Question: Find all users who have placed orders over $100"""

    @staticmethod
    def _mock_cand(**kwargs):
        """Create a mock candidate object with attribute access."""
        class C:
            pass
        c = C()
        for k, v in kwargs.items():
            setattr(c, k, v)
        # Support dict-style .get() for sort_key compatibility
        c.get = lambda key, default=None: kwargs.get(key, default)
        return c

    def test_none_exec_aggregate_basic(self):
        """Test none_exec_aggregate prompt generation."""
        from base.generator import build_none_exec_aggregate_prompt

        candidates = [
            "SELECT * FROM users",
            "SELECT name FROM users WHERE id IN (SELECT user_id FROM orders WHERE amount > 100)",
        ]
        prompt = build_none_exec_aggregate_prompt(self.test_question, candidates)

        self.assertIsInstance(prompt, str)
        self.assertGreater(len(prompt), 100)
        # Should contain candidates
        for sql in candidates:
            self.assertIn(sql, prompt)
        # Should contain instructions
        self.assertIn("Candidate", prompt)

    def test_none_exec_aggregate_single_candidate(self):
        """Test with single candidate."""
        from base.generator import build_none_exec_aggregate_prompt

        candidates = ["SELECT * FROM users"]
        prompt = build_none_exec_aggregate_prompt(self.test_question, candidates)

        self.assertIn("SELECT * FROM users", prompt)
        self.assertIn("Candidate 1", prompt)

    def test_exec_aggregate_basic(self):
        """Test exec_aggregate prompt with execution info."""
        from base.generator import build_exec_aggregate_prompt

        candidates = [
            self._mock_cand(
                sql="SELECT * FROM users WHERE age > 25",
                exec_info={
                    'syntax_valid': True,
                    'has_result': True,
                    'num_rows': 5,
                    'result': [(1, 'Alice', 30), (2, 'Bob', 35)],
                }
            ),
            self._mock_cand(
                sql="SELECT * FROM invalid_table",
                exec_info={
                    'syntax_valid': False,
                    'error_msg': "no such table: invalid_table",
                }
            ),
        ]

        prompt = build_exec_aggregate_prompt(self.test_question, candidates)

        self.assertIsInstance(prompt, str)
        # Should contain status indicators
        self.assertIn("HAS RESULT", prompt)
        self.assertIn("SYNTAX ERROR", prompt)

    def test_exec_aggregate_timeout(self):
        """Test exec_aggregate with timeout candidate."""
        from base.generator import build_exec_aggregate_prompt

        candidates = [
            self._mock_cand(
                sql="SELECT * FROM large_table",
                exec_info={'timeout': True}
            )
        ]

        prompt = build_exec_aggregate_prompt(self.test_question, candidates)
        self.assertIn("TIMEOUT", prompt)

    def test_exec_aggregate_empty_result(self):
        """Test exec_aggregate with empty result."""
        from base.generator import build_exec_aggregate_prompt

        candidates = [
            self._mock_cand(
                sql="SELECT * FROM users WHERE age > 100",
                exec_info={
                    'syntax_valid': True,
                    'has_result': False,
                    'num_rows': 0,
                }
            )
        ]

        prompt = build_exec_aggregate_prompt(self.test_question, candidates)
        self.assertIn("EMPTY RESULT", prompt)


class TestCriticExecutionEvidence(unittest.TestCase):
    """Test critic prompt execution evidence formatting."""

    def test_exec_status_includes_result_preview(self):
        from utils.parser.llm import get_exec_status_string

        status = get_exec_status_string(
            {
                'syntax_valid': True,
                'has_result': True,
                'num_rows': 1,
                'result': [[217547]],
            },
            include_preview=True,
        )

        self.assertEqual(
            status,
            "valid_nonempty; num_rows=1; result_preview=[[217547]]",
        )

    def test_group_prompt_expands_candidate_block(self):
        from base.critic import critic_group_prompt
        from base.structures import Candidate

        candidate = Candidate(
            sql="SELECT 1;",
            exec_info={
                'syntax_valid': True,
                'has_result': True,
                'num_rows': 1,
                'result': [[1]],
            },
        )

        prompt = critic_group_prompt("Database: SQLite\nQuestion: test?", [candidate])

        self.assertNotIn("{candidates_block}", prompt)
        self.assertIn("Precomputed execution evidence: valid_nonempty", prompt)
        self.assertIn("result_preview=[[1]]", prompt)


class TestLineagePrompts(unittest.TestCase):
    """Test Lineage-Evolve prompt templates."""

    def setUp(self):
        self.test_question = """Database Schema:
CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, age INTEGER);

Question: Find the oldest user"""

    def test_score_and_target_basic(self):
        """Test score_and_target prompt generation."""
        from base.critic import critic_prompt

        sql = "SELECT * FROM users ORDER BY age DESC LIMIT 1"
        prompt = critic_prompt(self.test_question, sql, "OK: 1 row")

        self.assertIsInstance(prompt, str)
        self.assertIn(sql, prompt)
        self.assertIn("OK: 1 row", prompt)
        # Should contain scoring rubrics
        self.assertIn("strict rubrics", prompt)
        # Should contain mutation targets
        self.assertIn("Mutation Targets", prompt)

    def test_score_and_target_custom_targets(self):
        """Test score_and_target with custom targets."""
        from base.critic import critic_prompt

        sql = "SELECT * FROM users"
        custom_targets = ["SELECT", "WHERE", "GENERAL"]
        prompt = critic_prompt(self.test_question, sql, "OK: 3 rows", custom_targets)

        self.assertIn("SELECT", prompt)
        self.assertIn("WHERE", prompt)
        self.assertIn("GENERAL", prompt)

    def test_aggregated_mutation_basic(self):
        """Test aggregated_mutation prompt generation."""
        from base.generator import build_aggregated_mutation_prompt

        class MockCand:
            pass
        c = MockCand()
        c.sql = "SELECT * FROM users"
        c.confidence = 5
        c.targets = ['WHERE', 'ORDER_BY']
        c.reasoning = "Missing filter for oldest"
        c.issues = "Need ORDER BY age DESC LIMIT 1"
        c.exec_info = {'syntax_valid': True, 'has_result': True, 'num_rows': 3}
        c.verifier_scores = {'alignment': 8, 'schema': 7, 'logic': 5, 'completeness': 4}

        prompt = build_aggregated_mutation_prompt(self.test_question, [c])

        self.assertIsInstance(prompt, str)
        self.assertIn("SELECT * FROM users", prompt)
        self.assertIn("confidence: 5/10", prompt)
        self.assertIn("WHERE, ORDER_BY", prompt)
        self.assertIn("Missing filter for oldest", prompt)

    def test_aggregated_mutation_multiple_candidates(self):
        """Test aggregated_mutation with multiple candidates."""
        from base.generator import build_aggregated_mutation_prompt

        class MockCand:
            pass

        c1 = MockCand()
        c1.sql = "SELECT MAX(age) FROM users"
        c1.confidence = 7
        c1.targets = ['SELECT']
        c1.reasoning = "Returns age not user"
        c1.issues = "SELECT full user info"
        c1.exec_info = {'syntax_valid': True, 'has_result': True, 'num_rows': 1}
        c1.verifier_scores = {'alignment': 9, 'schema': 8, 'logic': 7, 'completeness': 6}

        c2 = MockCand()
        c2.sql = "SELECT * FROM users ORDER BY age DESC LIMIT 1"
        c2.confidence = 9
        c2.targets = ['NONE']
        c2.reasoning = "Looks correct"
        c2.issues = ""
        c2.exec_info = {'syntax_valid': True, 'has_result': True, 'num_rows': 1}
        c2.verifier_scores = {'alignment': 10, 'schema': 10, 'logic': 9, 'completeness': 9}

        prompt = build_aggregated_mutation_prompt(self.test_question, [c1, c2])

        self.assertIn("2 Candidates", prompt)
        self.assertIn("Candidate 1", prompt)
        self.assertIn("Candidate 2", prompt)

    def test_format_exec_status(self):
        """Test format_exec_status utility."""
        from base.generator import format_exec_status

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
  "scores": {"alignment": 8, "schema": 8, "logic": 5, "completeness": 6},
  "issues": "Add ORDER BY age DESC",
  "target": "ORDER_BY"
}
```
'''
        result = self._parse_json_from_response(response)

        self.assertEqual(result['reasoning'], "Query missing ORDER BY")
        self.assertEqual(result['scores']['alignment'], 8)
        self.assertEqual(result['scores']['logic'], 5)
        self.assertEqual(result['target'], "ORDER_BY")
        self.assertEqual(result['issues'], "Add ORDER BY age DESC")

    def test_parse_score_and_target_multiple_targets(self):
        """Test parsing with multiple targets."""
        response = '''```json
{
  "reasoning": "Multiple issues",
  "scores": {"alignment": 6, "schema": 5, "logic": 4, "completeness": 3},
  "issues": "Fix SELECT and WHERE",
  "target": "SELECT, WHERE"
}
```'''
        result = self._parse_json_from_response(response)

        self.assertIn("SELECT", result['target'])
        self.assertIn("WHERE", result['target'])

    def test_parse_score_and_target_none_target(self):
        """Deprecated NONE target should be rewritten to GENERAL."""
        response = '''```json
{
  "reasoning": "Query looks correct",
  "scores": {"alignment": 10, "schema": 10, "logic": 9, "completeness": 9},
  "issues": "",
  "target": "NONE"
}
```'''
        result = self._parse_json_from_response(response)
        self.assertEqual(result['target'], "GENERAL")

    def test_confidence_is_avg_of_four_scores(self):
        """Test that confidence = avg(alignment, schema, logic, completeness)."""
        from utils.parser.llm import parse_score_and_target

        response = '{"reasoning": "test", "scores": {"alignment": 7, "schema": 8, "logic": 6, "completeness": 7}, "issues": "x", "target": "WHERE"}'
        parsed = parse_score_and_target(response)
        expected = (7 + 8 + 6 + 7) / 4.0  # 7.0
        self.assertAlmostEqual(parsed['confidence'], expected, places=2)
        self.assertEqual(parsed['alignment'], 7)
        self.assertNotIn('syntax', parsed)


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
        parser.add_argument("--method", type=str, default="co-evolve",
                           choices=["self-evolve", "co-evolve"])
        parser.add_argument("--K", type=int, default=8)
        parser.add_argument("--M", type=int, default=4)
        parser.add_argument("--T", type=int, default=5)
        parser.add_argument("--temperature", type=float, default=1.0)
        parser.add_argument("--use-experience", action="store_true", default=False)

        args = parser.parse_args(['--method', 'co-evolve', '--K', '16', '--M', '4'])
        self.assertEqual(args.method, 'co-evolve')
        self.assertEqual(args.K, 16)
        self.assertEqual(args.M, 4)
        self.assertEqual(args.T, 5)  # default
        self.assertFalse(args.use_experience)

        args2 = parser.parse_args(['--method', 'co-evolve', '--K', '8', '--use-experience'])
        self.assertTrue(args2.use_experience)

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
# EARLY STOP TESTS
# ============================================================================

class TestEarlyStop(unittest.TestCase):
    """Test EarlyStopPolicy three-level early stopping."""

    def _make_candidate(self, confidence=5.0, next_target='SELECT',
                        stopped=False, stop_reason='',
                        exec_info=None):
        """Create a mock Candidate-like object for testing."""
        class MockCandidate:
            pass
        c = MockCandidate()
        c.confidence = confidence
        c.next_target = next_target
        c.stopped = stopped
        c.stop_reason = stop_reason
        c.exec_info = exec_info or {'has_result': True, 'result_hash': 'abc123'}
        return c

    def _make_pool(self, candidates, early_stopped=False):
        """Create a mock ProblemState-like object."""
        class MockPool:
            pass
        pool = MockPool()
        pool.candidates = candidates
        pool.early_stopped = early_stopped

        def get_valid():
            return [c for c in candidates if c.exec_info.get('has_result', False)]
        pool.get_valid = get_valid

        def get_invalid():
            return [c for c in candidates if not c.exec_info.get('has_result', False)]
        pool.get_invalid = get_invalid

        return pool

    def _make_policy(self, **kwargs):
        """Create EarlyStopPolicy with test-friendly defaults (suppress logging)."""
        import logging
        logging.disable(logging.CRITICAL)
        try:
            from base.early_stop import EarlyStopPolicy
            policy = EarlyStopPolicy(**kwargs)
        finally:
            logging.disable(logging.NOTSET)
        return policy

    # ---- Level 1: Candidate ----

    def test_should_stop_candidate_none_target(self):
        """NONE target → should stop."""
        policy = self._make_policy()
        cand = self._make_candidate(confidence=5.0, next_target='NONE')
        should_stop, reason = policy.should_stop_candidate(cand)
        self.assertTrue(should_stop)
        self.assertEqual(reason, 'verifier_none')

    def test_should_stop_candidate_high_confidence(self):
        """High confidence → should stop."""
        policy = self._make_policy(candidate_conf_threshold=9.0)
        cand = self._make_candidate(confidence=9.5, next_target='SELECT')
        should_stop, reason = policy.should_stop_candidate(cand)
        self.assertTrue(should_stop)
        self.assertIn('high_conf', reason)

    def test_should_stop_candidate_normal(self):
        """Normal candidate → should not stop."""
        policy = self._make_policy()
        cand = self._make_candidate(confidence=5.0, next_target='WHERE')
        should_stop, reason = policy.should_stop_candidate(cand)
        self.assertFalse(should_stop)
        self.assertEqual(reason, '')

    def test_should_stop_candidate_none_disabled(self):
        """NONE target with stop_on_none=False → should not stop."""
        policy = self._make_policy(candidate_stop_on_none=False)
        cand = self._make_candidate(confidence=5.0, next_target='NONE')
        should_stop, reason = policy.should_stop_candidate(cand)
        self.assertFalse(should_stop)

    # ---- mark_stopped_candidates ----

    def test_mark_stopped_candidates(self):
        """Marks correct candidates, skips already-stopped."""
        policy = self._make_policy(candidate_conf_threshold=8.0)
        cands = [
            self._make_candidate(confidence=9.0, next_target='SELECT'),  # should stop (high conf)
            self._make_candidate(confidence=5.0, next_target='NONE'),    # should stop (NONE)
            self._make_candidate(confidence=3.0, next_target='WHERE'),   # should not stop
            self._make_candidate(confidence=9.0, next_target='JOIN', stopped=True),  # already stopped
        ]
        count = policy.mark_stopped_candidates(cands)
        self.assertEqual(count, 2)
        self.assertTrue(cands[0].stopped)
        self.assertTrue(cands[1].stopped)
        self.assertFalse(cands[2].stopped)
        self.assertTrue(cands[3].stopped)  # was already stopped

    # ---- Level 2: Problem ----

    def test_should_stop_problem_disabled(self):
        """Disabled → should not stop."""
        policy = self._make_policy(problem_enabled=False)
        pool = self._make_pool([self._make_candidate(confidence=10.0)])
        should_stop, reason = policy.should_stop_problem(pool, K=4)
        self.assertFalse(should_stop)
        self.assertEqual(reason, 'disabled')

    def test_should_stop_problem_insufficient_valid(self):
        """Not enough valid candidates → should not stop."""
        policy = self._make_policy(problem_min_valid_ratio=0.5)
        # Only 1 valid out of K=4 (need 2)
        cands = [
            self._make_candidate(confidence=9.0, exec_info={'has_result': True, 'result_hash': 'h1'}),
            self._make_candidate(confidence=2.0, exec_info={'has_result': False}),
        ]
        pool = self._make_pool(cands)
        should_stop, reason = policy.should_stop_problem(pool, K=4)
        self.assertFalse(should_stop)
        self.assertIn('valid=', reason)

    def test_should_stop_problem_high_conf_consistent(self):
        """High confidence + consistent results → should stop."""
        policy = self._make_policy(
            problem_conf_threshold=8.0,
            problem_consistency_ratio=0.5,
            problem_min_valid_ratio=0.25,
        )
        cands = [
            self._make_candidate(confidence=9.0, exec_info={'has_result': True, 'result_hash': 'h1'}),
            self._make_candidate(confidence=8.5, exec_info={'has_result': True, 'result_hash': 'h1'}),
            self._make_candidate(confidence=9.0, exec_info={'has_result': True, 'result_hash': 'h1'}),
            self._make_candidate(confidence=3.0, exec_info={'has_result': True, 'result_hash': 'h2'}),
        ]
        pool = self._make_pool(cands)
        should_stop, reason = policy.should_stop_problem(pool, K=4)
        self.assertTrue(should_stop)

    # ---- check_problem_no_improvement ----

    def test_check_problem_no_improvement_disabled(self):
        """Disabled (rounds=0) → should not stop."""
        policy = self._make_policy(problem_no_improve_rounds=0)
        should_stop, reason = policy.check_problem_no_improvement(0, 0.5)
        self.assertFalse(should_stop)
        self.assertEqual(reason, 'disabled')

    def test_check_problem_no_improvement_improving(self):
        """Improving scores → should not stop."""
        policy = self._make_policy(problem_no_improve_rounds=3)
        policy.check_problem_no_improvement(0, 0.5)
        policy.check_problem_no_improvement(0, 0.6)
        should_stop, reason = policy.check_problem_no_improvement(0, 0.7)
        self.assertFalse(should_stop)

    def test_check_problem_no_improvement_stagnant(self):
        """Stagnant scores → should stop."""
        policy = self._make_policy(problem_no_improve_rounds=2)
        policy.check_problem_no_improvement(0, 0.5)
        policy.check_problem_no_improvement(0, 0.5)
        should_stop, reason = policy.check_problem_no_improvement(0, 0.4)
        self.assertTrue(should_stop)
        self.assertIn('no_improve', reason)

    # ---- Level 3: Global ----

    def test_should_terminate_global_low_active(self):
        """Low active ratio → should terminate."""
        from base.structures import Problem
        policy = self._make_policy(global_active_ratio=0.2)
        # 1 active out of 5 = 20% == threshold, strict < means NOT terminated
        problems = [
            Problem(early_stop=True),
            Problem(early_stop=True),
            Problem(early_stop=True),
            Problem(early_stop=True),
            Problem(early_stop=False),
        ]
        should_stop, reason = policy.should_terminate_global(problems, iteration=2, T=5)
        self.assertFalse(should_stop)  # 20% == 0.2, not strictly below

        # 0 active out of 5 = 0% < 0.2 → should terminate
        problems_all_stopped = [Problem(early_stop=True)] * 5
        should_stop, reason = policy.should_terminate_global(problems_all_stopped, iteration=2, T=5)
        self.assertTrue(should_stop)

    def test_should_terminate_global_sufficient_active(self):
        """Sufficient active → should not terminate."""
        from base.structures import Problem
        policy = self._make_policy(global_active_ratio=0.1)
        problems = [Problem(early_stop=False)] * 8 + [Problem(early_stop=True)] * 2
        should_stop, reason = policy.should_terminate_global(problems, iteration=1, T=5)
        self.assertFalse(should_stop)

    # ---- check_global_no_improvement ----

    def test_check_global_no_improvement_disabled(self):
        """Disabled → should not stop."""
        policy = self._make_policy(global_no_improve_rounds=0)
        should_stop, reason = policy.check_global_no_improvement(0.5)
        self.assertFalse(should_stop)
        self.assertEqual(reason, 'disabled')

    def test_check_global_no_improvement_improving(self):
        """Improving → should not stop."""
        policy = self._make_policy(global_no_improve_rounds=3)
        policy.check_global_no_improvement(0.5)
        policy.check_global_no_improvement(0.6)
        should_stop, reason = policy.check_global_no_improvement(0.7)
        self.assertFalse(should_stop)

    def test_check_global_no_improvement_stagnant(self):
        """Stagnant → should stop."""
        policy = self._make_policy(global_no_improve_rounds=2)
        policy.check_global_no_improvement(0.5)
        policy.check_global_no_improvement(0.5)
        should_stop, reason = policy.check_global_no_improvement(0.4)
        self.assertTrue(should_stop)
        self.assertIn('global_no_improve', reason)

    # ---- reset_history ----

    def test_reset_history(self):
        """Reset clears all state."""
        policy = self._make_policy(problem_no_improve_rounds=2, global_no_improve_rounds=2)
        policy.check_problem_no_improvement(0, 0.5)
        policy.check_global_no_improvement(0.5)
        self.assertTrue(len(policy._problem_history) > 0)
        self.assertTrue(len(policy._global_history) > 0)

        policy.reset_history()
        self.assertEqual(len(policy._problem_history), 0)
        self.assertEqual(len(policy._global_history), 0)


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
    suite.addTests(loader.loadTestsFromTestCase(TestCriticExecutionEvidence))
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

    # Early Stop Tests
    print("\n" + "="*60)
    print("EARLY STOP TESTS")
    print("="*60)
    suite.addTests(loader.loadTestsFromTestCase(TestEarlyStop))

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

    parser = argparse.ArgumentParser(description='Run TTS2 unit tests')
    parser.add_argument('-v', '--verbose', type=int, default=2,
                       help='Verbosity level (0-2)')

    args = parser.parse_args()
    success = run_tests(verbosity=args.verbose)
    sys.exit(0 if success else 1)
