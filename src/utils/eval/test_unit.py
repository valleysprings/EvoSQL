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
import math
import pickle
import unittest
import tempfile
import sqlite3
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))  # src/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../multi_turn'))


class _FakeEvalCandidate:
    def __init__(self, sql, utility, result_hash, created_iter=0):
        self.sql = sql
        self.raw_response = sql
        self.utility = utility
        self.created_iter = created_iter
        self.valid = True
        self.exec_info = {
            "syntax_valid": True,
            "has_result": True,
            "result_hash": result_hash,
            "result": [(result_hash,)],
        }


class _FakeEvalPool:
    def __init__(self, raw_candidates, distinct_candidates):
        self.raw_candidates = raw_candidates
        self.distinct_candidates = distinct_candidates
        self.candidates = list(raw_candidates)
        self.current_iter = 0
        self.problem_meta = {
            "global_problem_idx": 0,
            "db_id": "db",
            "question": "q",
            "gold_sql": "SELECT 1",
        }

    def get_top_k(self, k, t=None, valid_only=False, deduplicate_results=True):
        candidates = self.distinct_candidates if deduplicate_results else self.raw_candidates
        return list(candidates)[:k]

    def get_by_iter_leq(self, t, valid_only=False):
        return list(self.candidates)


# ============================================================================
# PROMPT TESTS
# ============================================================================

class TestIterationPrompts(unittest.TestCase):
    """Test self-evolve prompt templates."""

    def setUp(self):
        self.test_schema = """CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, age INTEGER);
CREATE TABLE orders (id INTEGER, user_id INTEGER, amount REAL);"""
        self.test_question = "Find all users who have placed orders over $100"
        self.test_hint = "Use orders.amount to filter large orders."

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
        prompt = build_none_exec_aggregate_prompt(
            self.test_question,
            candidates,
            schema=self.test_schema,
            hint=self.test_hint,
        )

        self.assertIsInstance(prompt, str)
        self.assertGreater(len(prompt), 100)
        self.assertIn(f"Schema:\n{self.test_schema}", prompt)
        self.assertIn(f"Question: {self.test_question}", prompt)
        self.assertIn(f"Hint: {self.test_hint}", prompt)
        # Should contain candidates
        for sql in candidates:
            self.assertIn(sql, prompt)
        # Should contain instructions
        self.assertIn("Candidate", prompt)

    def test_none_exec_aggregate_single_candidate(self):
        """Test with single candidate."""
        from base.generator import build_none_exec_aggregate_prompt

        candidates = ["SELECT * FROM users"]
        prompt = build_none_exec_aggregate_prompt(
            self.test_question,
            candidates,
            schema=self.test_schema,
            hint=self.test_hint,
        )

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

        prompt = build_exec_aggregate_prompt(
            self.test_question,
            candidates,
            schema=self.test_schema,
            hint=self.test_hint,
        )

        self.assertIsInstance(prompt, str)
        self.assertIn(f"Schema:\n{self.test_schema}", prompt)
        self.assertIn(f"Question: {self.test_question}", prompt)
        self.assertIn(f"Hint: {self.test_hint}", prompt)
        # Should contain status indicators
        self.assertIn("OK: 5 rows", prompt)
        self.assertIn("Syntax error", prompt)

    def test_exec_aggregate_timeout(self):
        """Test exec_aggregate with timeout candidate."""
        from base.generator import build_exec_aggregate_prompt

        candidates = [
            self._mock_cand(
                sql="SELECT * FROM large_table",
                exec_info={'timeout': True}
            )
        ]

        prompt = build_exec_aggregate_prompt(
            self.test_question,
            candidates,
            schema=self.test_schema,
            hint=self.test_hint,
        )
        self.assertIn("Timeout", prompt)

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

        prompt = build_exec_aggregate_prompt(
            self.test_question,
            candidates,
            schema=self.test_schema,
            hint=self.test_hint,
        )
        self.assertIn("Empty result", prompt)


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

    def test_exec_status_flags_all_null_result_preview(self):
        from utils.parser.llm import get_exec_status_string

        status = get_exec_status_string(
            {
                'syntax_valid': True,
                'has_result': True,
                'num_rows': 3,
                'result': [[None], [None], [None]],
            },
            include_preview=True,
        )

        self.assertEqual(
            status,
            "valid_nonempty; num_rows=3; result_quality=all_null_values; result_preview=[[null], [null], [null]]",
        )

    def test_exec_status_flags_partial_null_result_preview(self):
        from utils.parser.llm import get_exec_status_string

        status = get_exec_status_string(
            {
                'syntax_valid': True,
                'has_result': True,
                'num_rows': 2,
                'result': [["A", None], ["B", 1]],
            },
            include_preview=True,
        )

        self.assertEqual(
            status,
            'valid_nonempty; num_rows=2; result_quality=contains_null_values; result_preview=[["A", null], ["B", 1]]',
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

        prompt = critic_group_prompt(
            "Database: SQLite",
            "test?",
            "",
            [candidate],
            use_cluster_mode=False,
        )

        self.assertNotIn("{candidates_block}", prompt)
        self.assertIn("Precomputed execution evidence: valid_nonempty", prompt)
        self.assertIn("result_preview=[[1]]", prompt)

    def test_bestofk_requires_fatal_error_to_override_candidate_1(self):
        from types import SimpleNamespace
        from base.critic import rerank_best_of_n_candidates

        class FakeLLM:
            def chat(self, prompts, sampling_params, chat_template_kwargs=None):
                return [
                    SimpleNamespace(
                        outputs=[
                            SimpleNamespace(
                                text='{"reasoning":"prefer 2","candidate_1_fatal_error":false,"best_candidate":2}'
                            )
                        ]
                    )
                ]

        old_env = os.environ.get("TTS2_BESTOFK_REQUIRE_FATAL")
        os.environ["TTS2_BESTOFK_REQUIRE_FATAL"] = "1"
        try:
            result = rerank_best_of_n_candidates(
                pred_records=[{"schema": "CREATE TABLE t(x);", "question": "q", "hint": ""}],
                pred_sqls_list=[["SELECT 1", "SELECT 2"]],
                raw_exec_infos_list=[[
                    {"syntax_valid": True, "has_result": True, "num_rows": 1, "result": [[1]]},
                    {"syntax_valid": True, "has_result": True, "num_rows": 1, "result": [[2]]},
                ]],
                render_prompt_fn=lambda prompt, phase="critic": [{"role": "user", "content": prompt}],
                critic_llm=FakeLLM(),
                K=2,
            )
        finally:
            if old_env is None:
                os.environ.pop("TTS2_BESTOFK_REQUIRE_FATAL", None)
            else:
                os.environ["TTS2_BESTOFK_REQUIRE_FATAL"] = old_env

        self.assertEqual(result["pred_sqls_list"][0], ["SELECT 1", "SELECT 2"])
        self.assertFalse(result["selections"][0]["overrode_utility"])

    def test_bestofk_allows_fatal_error_override(self):
        from types import SimpleNamespace
        from base.critic import rerank_best_of_n_candidates

        class FakeLLM:
            def chat(self, prompts, sampling_params, chat_template_kwargs=None):
                return [
                    SimpleNamespace(
                        outputs=[
                            SimpleNamespace(
                                text='{"reasoning":"candidate 1 wrong","candidate_1_fatal_error":true,"best_candidate":2}'
                            )
                        ]
                    )
                ]

        result = rerank_best_of_n_candidates(
            pred_records=[{"schema": "CREATE TABLE t(x);", "question": "q", "hint": ""}],
            pred_sqls_list=[["SELECT 1", "SELECT 2"]],
            raw_exec_infos_list=[[
                {"syntax_valid": True, "has_result": True, "num_rows": 1, "result": [[1]]},
                {"syntax_valid": True, "has_result": True, "num_rows": 1, "result": [[2]]},
            ]],
            render_prompt_fn=lambda prompt, phase="critic": [{"role": "user", "content": prompt}],
            critic_llm=FakeLLM(),
            K=2,
        )

        self.assertEqual(result["pred_sqls_list"][0], ["SELECT 2", "SELECT 1"])
        self.assertTrue(result["selections"][0]["overrode_utility"])

    def test_deterministic_clamp_valid_nonempty_keeps_score(self):
        from base.critic import _apply_execution_hard_cap

        parsed = {
            "parsed": True,
            "scores": {"score": 10.0},
            "score_fields": ["score"],
            "score": 10.0,
            "confidence": 10.0,
            "issues": "none",
        }
        exec_info = {"syntax_valid": True, "has_result": True, "num_rows": 1, "result": [[1]]}

        capped = _apply_execution_hard_cap(parsed, exec_info)

        self.assertEqual(capped["score"], 10.0)
        self.assertEqual(capped["confidence"], 10.0)

    def test_deterministic_clamp_valid_empty_soft_caps_to_6(self):
        from base.critic import _apply_execution_hard_cap

        parsed = {
            "parsed": True,
            "scores": {"score": 9.0},
            "score_fields": ["score"],
            "score": 9.0,
            "confidence": 9.0,
            "issues": "none",
        }
        exec_info = {"syntax_valid": True, "has_result": False, "num_rows": 0, "result": []}

        capped = _apply_execution_hard_cap(parsed, exec_info)

        self.assertEqual(capped["score"], 6.0)
        self.assertEqual(capped["confidence"], 6.0)
        self.assertIn("returned no rows", capped["issues"])

    def test_deterministic_clamp_error_timeout_hard_caps_unchanged(self):
        from base.critic import _apply_execution_hard_cap

        parsed = {
            "parsed": True,
            "scores": {"score": 9.0},
            "score_fields": ["score"],
            "score": 9.0,
            "confidence": 9.0,
            "issues": "none",
        }

        error_capped = _apply_execution_hard_cap(
            dict(parsed),
            {"syntax_valid": False, "has_result": False, "error_msg": "no such table"},
        )
        timeout_capped = _apply_execution_hard_cap(
            dict(parsed),
            {"syntax_valid": True, "has_result": False, "timeout": True, "error_msg": "timeout"},
        )

        self.assertEqual(error_capped["confidence"], -1.0)
        self.assertEqual(timeout_capped["confidence"], 0.0)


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
        from utils.parser.llm import parse_score_and_target

        response = '''```json
{
  "reasoning": "Query looks correct",
  "scores": {"alignment": 10, "schema": 10, "logic": 9, "completeness": 9},
  "issues": "",
  "target": "NONE"
}
```'''
        result = parse_score_and_target(response)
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

    def test_parse_score_and_target_ignores_removed_diagnostics(self):
        """Removed critic diagnostics should not be normalized into parser output."""
        from utils.parser.llm import parse_score_and_target

        response = json.dumps({
            "score": 9,
            "issues": "problem: metric mismatch; fix: use requested metric",
        })

        parsed = parse_score_and_target(response)

        self.assertTrue(parsed["parsed"])
        self.assertEqual(parsed["score"], 9)
        self.assertNotIn("checks", parsed)
        self.assertNotIn("risk_flags", parsed)
        self.assertNotIn("evidence_basis", parsed)

    def test_parse_group_score_and_target_minimal_payload(self):
        """Group parser should accept the compact score/issues payload."""
        from utils.parser.llm import parse_group_score_and_target

        response = json.dumps({
            "cumulative_summary": "one candidate",
            "evaluations": [
                {
                    "candidate_index": 1,
                    "score": 8,
                    "issues": "none",
                }
            ],
        })

        parsed = parse_group_score_and_target(response, expected_count=1)
        evaluation = parsed["evaluations"][1]

        self.assertTrue(evaluation["parsed"])
        self.assertEqual(evaluation["score"], 8)
        self.assertNotIn("checks", evaluation)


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


class TestUtilityScoring(unittest.TestCase):
    """Test utility scoring against SQL de-duplication semantics."""

    def _candidate(self, sql, created_iter, raw_score, result_hash=42):
        from base.structures import Candidate

        return Candidate(
            sql=sql,
            exec_info={
                'syntax_valid': True,
                'has_result': True,
                'result_hash': result_hash,
                'result': [(1,)],
            },
            valid=True,
            syntax_only_valid=True,
            raw_score=raw_score,
            created_iter=created_iter,
        )

    def test_duplicate_sql_uses_latest_timestamp_and_unique_consistency_count(self):
        from memory.score import latest_sql_representatives, update_candidate_scores

        older = self._candidate("SELECT 1", created_iter=0, raw_score=8.0)
        latest = self._candidate(" select   1 ", created_iter=2, raw_score=10.0)
        same_result_other_sql = self._candidate("SELECT 1 AS value", created_iter=1, raw_score=9.0)
        candidates = [older, latest, same_result_other_sql]

        update_candidate_scores(
            candidates=candidates,
            scored_candidates=candidates,
            current_iter=3,
            normalize_sql_fn=lambda sql: ' '.join(sql.lower().split()),
            gamma=0.5,
            consistency_weight=1.0,
            tau=5.0,
        )

        reps = latest_sql_representatives(candidates, lambda sql: ' '.join(sql.lower().split()))
        self.assertEqual({c.created_iter for c in reps}, {1, 2})

        expected_consistency = math.log(1 + 2)
        self.assertAlmostEqual(older.consistency_bonus, expected_consistency)
        self.assertAlmostEqual(latest.consistency_bonus, expected_consistency)

        # Duplicate SQL raw scores are averaged: (8 + 10) / 2 = 9.
        # Configured utility confidence normalization divides by 2, so the
        # decayed term is 4.5 * 0.5 ** (3 - latest_occurrence_iter=2).
        expected_duplicate_utility = 2.25 + expected_consistency
        self.assertAlmostEqual(older.utility, expected_duplicate_utility)
        self.assertAlmostEqual(latest.utility, expected_duplicate_utility)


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

    def test_actual_parser_allows_reasoning_before_sql(self):
        """Actual parser should extract final SQL after brief reasoning."""
        from utils.parser.llm import extract_sql_from_response

        response = """Reasoning:
Use the users table and filter by age.

Final SQL:
```sql
SELECT name FROM users WHERE age > 18;
```"""
        sql = extract_sql_from_response(response)
        self.assertEqual(sql, "SELECT name FROM users WHERE age > 18;")

    def test_actual_fallback_parser_allows_raw_cte_after_reasoning(self):
        """Fallback parser should keep the leading WITH clause for raw CTE SQL."""
        from utils.parser.llm import extract_sql_from_response_fallback

        response = """Reasoning:
Build a CTE first.

Final SQL:
WITH active_users AS (SELECT id FROM users WHERE active = 1)
SELECT id FROM active_users;"""
        sql = extract_sql_from_response_fallback(response)
        self.assertEqual(
            sql,
            "WITH active_users AS (SELECT id FROM users WHERE active = 1)\nSELECT id FROM active_users",
        )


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

    def test_metric_k_values_include_standard_cutoffs(self):
        """Non-power-of-two sampling sizes prefer nearby power-of-two metrics."""
        from utils.eval.sql_execution import build_metric_k_values
        from utils.eval.grid_eval import build_eval_k_values

        expected = [48, 32, 16, 8, 4]
        self.assertEqual(build_metric_k_values(48), expected)
        self.assertEqual(build_eval_k_values(48), expected)

    def test_metric_k_values_keep_power_of_two_behavior(self):
        """Power-of-two sampling sizes keep the existing K grid."""
        from utils.eval.sql_execution import build_metric_k_values
        from utils.eval.grid_eval import build_eval_k_values

        expected = [16, 8, 4]
        self.assertEqual(build_metric_k_values(16), expected)
        self.assertEqual(build_eval_k_values(16), expected)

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

    def test_extract_checkpoint_distinct_uses_pool_ranking(self):
        """Distinct extraction should preserve Pool.get_top_k ranking policy."""
        from utils.eval.grid_eval import extract_checkpoint

        raw = [
            _FakeEvalCandidate("SELECT raw_rank_1", 10.0, "a", created_iter=1),
            _FakeEvalCandidate("SELECT raw_rank_2", 9.0, "b", created_iter=0),
        ]
        distinct = [
            _FakeEvalCandidate("SELECT distinct_rank_1", 1.0, "c", created_iter=0),
            raw[0],
        ]
        problem = SimpleNamespace(
            pool=_FakeEvalPool(raw, distinct),
            db_id="db",
            question="q",
            gold_sql="SELECT 1",
            schema="",
            hint="",
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_file = os.path.join(tmpdir, "problems.pkl")
            output_file = os.path.join(tmpdir, "results.json")
            with open(checkpoint_file, "wb") as f:
                pickle.dump([problem], f)

            extract_checkpoint(checkpoint_file, output_file, max_candidates=2)

            with open(output_file, encoding="utf-8") as f:
                extracted = json.load(f)

        self.assertEqual(extracted[0]["pred_sqls"][0], "SELECT raw_rank_1")
        self.assertEqual(extracted[0]["pred_sqls_distinct"][0], "SELECT distinct_rank_1")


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
    """Test EarlyStopPolicy current early stopping."""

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
        c.valid = c.exec_info.get('has_result', False)
        return c

    def _make_pool(self, candidates, early_stopped=False):
        """Create a mock ProblemState-like object."""
        class MockPool:
            pass
        pool = MockPool()
        pool.candidates = candidates
        pool.early_stopped = early_stopped
        pool.current_iter = 0

        def get_valid():
            return [c for c in candidates if c.exec_info.get('has_result', False)]
        pool.get_valid = get_valid

        def get_invalid():
            return [c for c in candidates if not c.exec_info.get('has_result', False)]
        pool.get_invalid = get_invalid

        def get_top_k(K, t=None, valid_only=False):
            top_k = candidates[:K]
            if valid_only:
                return [c for c in top_k if c.valid]
            return top_k
        pool.get_top_k = get_top_k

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

    # ---- Problem ----

    def test_default_min_rounds_allows_immediate_problem_stop(self):
        """Default min_rounds=0 lets round-0 high-confidence consistency stop."""
        policy = self._make_policy(
            tau=9.0,
            consistency_ratio=0.9,
            valid_ratio_threshold=0.9,
        )
        cands = [
            self._make_candidate(confidence=9.5, exec_info={'has_result': True, 'result_hash': 'h1'})
            for _ in range(4)
        ]
        pool = self._make_pool(cands)
        should_stop, reason = policy.should_stop_problem(pool, K=4)
        self.assertTrue(should_stop)
        self.assertIn('consistency=100.0%', reason)

    def test_min_rounds_one_allows_stop_after_elicit(self):
        """min_rounds=1 allows stopping after iteration 0 has completed."""
        policy = self._make_policy(
            min_rounds=1,
            tau=9.0,
            consistency_ratio=0.9,
            valid_ratio_threshold=0.9,
        )
        cands = [
            self._make_candidate(confidence=9.5, exec_info={'has_result': True, 'result_hash': 'h1'})
            for _ in range(4)
        ]
        pool = self._make_pool(cands)
        pool.current_iter = 0
        should_stop, reason = policy.should_stop_problem(pool, K=4)
        self.assertTrue(should_stop)
        self.assertIn('consistency=100.0%', reason)

    def test_should_stop_problem_insufficient_valid(self):
        """Not enough valid candidates → should not stop."""
        policy = self._make_policy(valid_ratio_threshold=0.5, tau=9.0)
        cands = [
            self._make_candidate(confidence=9.0, exec_info={'has_result': True, 'result_hash': 'h1'}),
            self._make_candidate(confidence=2.0, exec_info={'has_result': False}),
            self._make_candidate(confidence=2.0, exec_info={'has_result': False}),
        ]
        pool = self._make_pool(cands)
        should_stop, reason = policy.should_stop_problem(pool, K=4)
        self.assertFalse(should_stop)
        self.assertIn('valid_ratio=', reason)

    def test_should_stop_problem_high_conf_consistent(self):
        """High confidence + consistent results → should stop."""
        policy = self._make_policy(
            tau=8.0,
            consistency_ratio=0.5,
            valid_ratio_threshold=0.25,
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
        self.assertIn('consistency=', reason)

    def test_no_score_cluster_mode_uses_valid_consistency_only(self):
        """Cluster no-score fallback should not require critic confidence."""
        policy = self._make_policy(
            tau=9.0,
            consistency_ratio=0.9,
            valid_ratio_threshold=0.9,
        )
        cands = [
            self._make_candidate(confidence=0.0, exec_info={'has_result': True, 'result_hash': 'h1'}),
            self._make_candidate(confidence=0.0, exec_info={'has_result': True, 'result_hash': 'h1'}),
            self._make_candidate(confidence=0.0, exec_info={'has_result': True, 'result_hash': 'h1'}),
            self._make_candidate(confidence=0.0, exec_info={'has_result': True, 'result_hash': 'h1'}),
        ]
        pool = self._make_pool(cands)
        should_stop, reason = policy.should_stop_problem(pool, K=4, require_confidence=False)
        self.assertTrue(should_stop)
        self.assertIn('valid_count=4/4', reason)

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
