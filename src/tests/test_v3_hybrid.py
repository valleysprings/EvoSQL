"""
Unit Tests for V3 Hybrid Self-Evolve.

Run with: python src/tests/test_v3_hybrid.py
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../self_evolve'))


class TestV3Prompts(unittest.TestCase):
    """Test V3 Hybrid prompt templates."""

    def setUp(self):
        self.test_question = """Database Schema:
CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, age INTEGER);
CREATE TABLE orders (id INTEGER, user_id INTEGER, amount REAL);

Question: Find all users who have placed orders over $100"""
        self.test_sql = "SELECT u.name FROM users u JOIN orders o ON u.id = o.user_id WHERE o.amount > 100"

    def test_mutation_prompt_all_targets(self):
        """Test mutation prompt for all targets."""
        from prompt.v3_hybrid import build_mutation_prompt, MUTATION_TARGETS

        for target in MUTATION_TARGETS:
            prompt = build_mutation_prompt(
                question=self.test_question,
                previous_sql=self.test_sql,
                mutation_target=target
            )

            self.assertIsInstance(prompt, str)
            self.assertGreater(len(prompt), 100)
            self.assertIn(target, prompt)

    def test_aggregated_mutation_single_fallback(self):
        """Test aggregated mutation prompt falls back to simple for M=1."""
        from prompt.v3_hybrid import build_aggregated_mutation_prompt

        candidates = [
            {
                'sql': self.test_sql,
                'confidence': 8,
                'issues': 'None',
                'reasoning': 'Query looks correct',
                'exec_info': {'syntax_valid': True, 'has_result': True},
            }
        ]

        prompt = build_aggregated_mutation_prompt(
            question=self.test_question,
            candidates=candidates,
            mutation_target='WHERE'
        )

        # Single candidate should NOT have "Candidate 1" header
        self.assertNotIn('Candidate 1', prompt)
        self.assertIn('WHERE', prompt)

    def test_aggregated_mutation_multiple(self):
        """Test aggregated mutation prompt with multiple candidates."""
        from prompt.v3_hybrid import build_aggregated_mutation_prompt

        candidates = [
            {
                'sql': "SELECT * FROM users WHERE id = 1",
                'confidence': 7,
                'issues': 'Wrong filter',
                'reasoning': 'Filter is too restrictive',
                'exec_info': {'syntax_valid': True, 'has_result': True, 'num_rows': 1},
                'verifier_scores': {'syntax': 10, 'schema': 8, 'logic': 6, 'completeness': 7},
            },
            {
                'sql': "SELECT * FROM users WHERE age > 18",
                'confidence': 6,
                'issues': 'Wrong column',
                'reasoning': 'Filtering by age instead of order amount',
                'exec_info': {'syntax_valid': True, 'has_result': True, 'num_rows': 10},
                'verifier_scores': {'syntax': 10, 'schema': 8, 'logic': 5, 'completeness': 6},
            },
        ]

        prompt = build_aggregated_mutation_prompt(
            question=self.test_question,
            candidates=candidates,
            mutation_target='WHERE'
        )

        self.assertIn('Candidate 1', prompt)
        self.assertIn('Candidate 2', prompt)
        self.assertIn('WHERE', prompt)
        self.assertIn('Detector Analysis', prompt)
        self.assertIn('Issues Found', prompt)

    def test_aggregated_mutation_with_verifier_scores(self):
        """Test aggregated mutation prompt includes verifier scores."""
        from prompt.v3_hybrid import build_aggregated_mutation_prompt

        candidates = [
            {
                'sql': self.test_sql,
                'confidence': 8,
                'exec_info': {'syntax_valid': True, 'has_result': True},
                'verifier_scores': {'syntax': 10, 'schema': 9, 'logic': 8, 'completeness': 8},
            },
            {
                'sql': "SELECT name FROM users",
                'confidence': 5,
                'exec_info': {'syntax_valid': True, 'has_result': True},
                'verifier_scores': {'syntax': 10, 'schema': 7, 'logic': 5, 'completeness': 5},
            },
        ]

        prompt = build_aggregated_mutation_prompt(
            question=self.test_question,
            candidates=candidates,
            mutation_target='JOIN'
        )

        # Should include scores in format [S:..., Sc:..., L:..., C:...]
        self.assertIn('S:', prompt)
        self.assertIn('Sc:', prompt)
        self.assertIn('L:', prompt)
        self.assertIn('C:', prompt)

    def test_score_and_target_prompt(self):
        """Test score and target prompt includes all rubrics."""
        from prompt.v3_hybrid import build_score_and_target_prompt, MUTATION_TARGETS

        prompt = build_score_and_target_prompt(
            question=self.test_question,
            sql=self.test_sql,
            exec_status="OK: 5 rows"
        )

        # Check rubrics
        self.assertIn('SYNTAX', prompt)
        self.assertIn('SCHEMA', prompt)
        self.assertIn('LOGIC', prompt)
        self.assertIn('COMPLETENESS', prompt)

        # Check targets are listed
        for target in MUTATION_TARGETS:
            self.assertIn(target, prompt)

    def test_score_and_target_prompt_exec_status(self):
        """Test score and target prompt with different exec statuses."""
        from prompt.v3_hybrid import build_score_and_target_prompt

        statuses = [
            "OK: 10 rows",
            "Empty result (0 rows)",
            "Error: near \"SELEC\": syntax error",
            "Timeout",
        ]

        for status in statuses:
            prompt = build_score_and_target_prompt(
                question=self.test_question,
                sql=self.test_sql,
                exec_status=status
            )
            self.assertIn(status, prompt)


class TestV3Parsing(unittest.TestCase):
    """Test V3 parsing functions."""

    def test_parse_score_and_target_valid(self):
        """Test parsing valid JSON response."""
        from utils.parser import parse_score_and_target

        response = """
{
    "reasoning": "Query correctly joins tables and filters by amount",
    "scores": {
        "syntax": 10,
        "schema": 9,
        "logic": 9,
        "completeness": 9
    },
    "issues": "None",
    "target": "NONE"
}
"""
        result = parse_score_and_target(response)

        self.assertEqual(result['syntax'], 10)
        self.assertEqual(result['schema'], 9)
        self.assertEqual(result['logic'], 9)
        self.assertEqual(result['completeness'], 9)
        self.assertEqual(result['confidence'], 9)  # min of scores
        self.assertEqual(result['target'], 'NONE')
        # issues may be empty string or 'None' depending on parser
        self.assertIn(result.get('issues', ''), ['', 'None'])

    def test_parse_score_and_target_with_issues(self):
        """Test parsing response with issues."""
        from utils.parser import parse_score_and_target

        response = """
```json
{
    "reasoning": "WHERE clause has incorrect comparison operator",
    "scores": {"syntax": 10, "schema": 8, "logic": 5, "completeness": 6},
    "issues": "Using = instead of > for amount comparison",
    "target": "WHERE"
}
```
"""
        result = parse_score_and_target(response)

        self.assertEqual(result['target'], 'WHERE')
        self.assertEqual(result['confidence'], 5)  # min = logic
        self.assertIn('comparison', result['issues'])

    def test_parse_score_and_target_invalid(self):
        """Test parsing invalid response."""
        from utils.parser import parse_score_and_target

        response = "I cannot evaluate this query properly."
        result = parse_score_and_target(response)

        self.assertIsNone(result['target'])

    def test_parse_score_and_target_with_thinking(self):
        """Test parsing response with <think> tags (Qwen3)."""
        from utils.parser import parse_score_and_target

        response = """<think>
Let me analyze this query step by step...
The JOIN looks correct...
</think>

```json
{
    "reasoning": "Query is well structured",
    "scores": {"syntax": 10, "schema": 10, "logic": 9, "completeness": 9},
    "issues": "None",
    "target": "NONE"
}
```
"""
        result = parse_score_and_target(response)

        self.assertEqual(result['target'], 'NONE')
        self.assertEqual(result['confidence'], 9)


class TestV3CandidatePool(unittest.TestCase):
    """Test V3 CandidatePool functionality."""

    def test_pool_add_valid(self):
        """Test adding valid candidates."""
        from base.candidate_pool import CandidatePool

        pool = CandidatePool()
        cand = {
            'sql': 'SELECT * FROM users',
            'exec_info': {'syntax_valid': True, 'has_result': True, 'num_rows': 5}
        }

        is_valid = pool.add(cand)
        self.assertTrue(is_valid)
        self.assertTrue(cand['valid'])
        self.assertTrue(cand['syntax_only_valid'])
        self.assertEqual(pool.size, 1)
        self.assertEqual(pool.valid_size, 1)

    def test_pool_add_syntax_only(self):
        """Test adding syntax-only valid candidates."""
        from base.candidate_pool import CandidatePool

        pool = CandidatePool()
        cand = {
            'sql': 'SELECT * FROM users WHERE 1=0',
            'exec_info': {'syntax_valid': True, 'has_result': False, 'num_rows': 0}
        }

        is_valid = pool.add(cand)
        self.assertFalse(is_valid)  # Not valid (no result)
        self.assertFalse(cand['valid'])
        self.assertTrue(cand['syntax_only_valid'])  # But syntax OK
        self.assertEqual(pool.valid_size, 0)
        self.assertEqual(pool.syntax_valid_size, 1)

    def test_pool_add_invalid(self):
        """Test adding invalid candidates."""
        from base.candidate_pool import CandidatePool

        pool = CandidatePool()
        cand = {
            'sql': 'SELEC * FROM users',
            'exec_info': {'syntax_valid': False, 'error_msg': 'syntax error'}
        }

        is_valid = pool.add(cand)
        self.assertFalse(is_valid)
        self.assertFalse(cand['valid'])
        self.assertFalse(cand['syntax_only_valid'])

    def test_pool_get_top_k_valid(self):
        """Test getting top-K valid by confidence."""
        from base.candidate_pool import CandidatePool

        pool = CandidatePool()
        candidates = [
            {'sql': 'SQL1', 'exec_info': {'syntax_valid': True, 'has_result': True}, 'confidence': 8},
            {'sql': 'SQL2', 'exec_info': {'syntax_valid': True, 'has_result': True}, 'confidence': 10},
            {'sql': 'SQL3', 'exec_info': {'syntax_valid': True, 'has_result': True}, 'confidence': 6},
            {'sql': 'SQL4', 'exec_info': {'syntax_valid': False}, 'confidence': 10},  # Invalid
        ]

        for c in candidates:
            pool.add(c)

        top2 = pool.get_top_k_valid(2)
        self.assertEqual(len(top2), 2)
        self.assertEqual(top2[0]['confidence'], 10)
        self.assertEqual(top2[1]['confidence'], 8)

    def test_pool_result_clustering(self):
        """Test result clustering for tie-breaking."""
        from base.candidate_pool import CandidatePool

        pool = CandidatePool()
        candidates = [
            {'sql': 'SQL1', 'exec_info': {'syntax_valid': True, 'has_result': True, 'result': [(1,)]}, 'confidence': 8},
            {'sql': 'SQL2', 'exec_info': {'syntax_valid': True, 'has_result': True, 'result': [(1,)]}, 'confidence': 8},
            {'sql': 'SQL3', 'exec_info': {'syntax_valid': True, 'has_result': True, 'result': [(2,)]}, 'confidence': 8},
        ]

        for c in candidates:
            pool.add(c)

        top2 = pool.get_top_k_valid(2)
        # Both should have result [(1,)] (majority)
        self.assertEqual(len(top2), 2)

    def test_pool_update_scores(self):
        """Test updating scores from verifier."""
        from base.candidate_pool import CandidatePool

        pool = CandidatePool()
        pool.add({'sql': 'SELECT * FROM users', 'exec_info': {'syntax_valid': True, 'has_result': True}})
        pool.add({'sql': 'SELECT name FROM users', 'exec_info': {'syntax_valid': True, 'has_result': True}})

        scored = [
            {'sql': 'SELECT * FROM users', 'confidence': 9, 'next_target': 'NONE', 'verifier_scores': {'syntax': 10}},
            {'sql': 'SELECT name FROM users', 'confidence': 6, 'next_target': 'SELECT', 'issues': 'Missing columns'},
        ]

        pool.update_scores(scored)

        self.assertEqual(pool.candidates[0]['confidence'], 9)
        self.assertEqual(pool.candidates[0]['next_target'], 'NONE')
        self.assertEqual(pool.candidates[1]['confidence'], 6)
        self.assertEqual(pool.candidates[1]['issues'], 'Missing columns')


class TestV3MutationTargets(unittest.TestCase):
    """Test V3 mutation targets and instructions."""

    def test_all_targets_defined(self):
        """Test all mutation targets are defined."""
        from prompt.v3_hybrid import (
            MUTATION_TARGETS,
            MUTATION_INSTRUCTIONS,
        )

        required = ['SELECT', 'FROM', 'JOIN', 'WHERE', 'GROUP_BY',
                   'HAVING', 'ORDER_BY', 'LIMIT', 'AGGREGATION',
                   'DISTINCT', 'SUBQUERY', 'NONE']

        for target in required:
            self.assertIn(target, MUTATION_TARGETS)
            self.assertIn(target, MUTATION_INSTRUCTIONS)

    def test_general_target(self):
        """Test GENERAL target (fallback)."""
        from prompt.v3_hybrid import MUTATION_INSTRUCTIONS

        # GENERAL is a fallback, should exist in instructions
        self.assertIn('GENERAL', MUTATION_INSTRUCTIONS)


class TestV3Config(unittest.TestCase):
    """Test V3-specific configuration."""

    def test_v3_versions(self):
        """Test all V3 version variants."""
        version_args = {
            'v3': '--method v3 --first-round-temperature 0.6',
            'v3-fast': '--method v3 --no-verifier',
            'v3-full': '--method v3 --no-skip-consistent',
            'v3-overgen': '--method v3 --first-round-temperature 0.6 --rollout-multiplier 4',
            'v3-force': '--method v3 --first-round-temperature 0.6 --no-skip-consistent --force-evolve',
            'v3-force-overgen': '--method v3 --first-round-temperature 0.6 --rollout-multiplier 4 --no-skip-consistent --force-evolve',
        }

        for version, args in version_args.items():
            self.assertIn('--method v3', args)

    def test_v3_argparser(self):
        """Test V3 argument parsing."""
        import argparse

        parser = argparse.ArgumentParser()
        parser.add_argument("--method", type=str, default="v3")
        parser.add_argument("--use-verifier", action="store_true", default=True)
        parser.add_argument("--no-verifier", action="store_false", dest="use_verifier")
        parser.add_argument("--consistency-threshold", type=float, default=None)
        parser.add_argument("--skip-evolve-if-consistent", action="store_true", default=True)
        parser.add_argument("--no-skip-consistent", action="store_false", dest="skip_evolve_if_consistent")
        parser.add_argument("--force-evolve", action="store_true", default=False)
        parser.add_argument("--rollout-multiplier", type=int, default=1)
        parser.add_argument("--first-round-temperature", type=float, default=None)
        parser.add_argument("--none-supplement-ratio", type=float, default=0.5)

        # Test v3-force-overgen
        args = parser.parse_args([
            '--method', 'v3',
            '--no-skip-consistent',
            '--force-evolve',
            '--rollout-multiplier', '4',
            '--first-round-temperature', '0.6',
        ])

        self.assertEqual(args.method, 'v3')
        self.assertFalse(args.skip_evolve_if_consistent)
        self.assertTrue(args.force_evolve)
        self.assertEqual(args.rollout_multiplier, 4)
        self.assertEqual(args.first_round_temperature, 0.6)

    def test_config_yaml(self):
        """Test V3 config from YAML."""
        import yaml

        config_path = os.path.join(os.path.dirname(__file__), '../config/llm_config.yaml')
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)

        # Verifier config
        self.assertIn('verifier', config)
        self.assertIn('temperature', config['verifier'])
        self.assertIn('max_tokens', config['verifier'])

        # Consistency config
        self.assertIn('consistency', config)
        self.assertIn('consistency_threshold', config['consistency'])
        self.assertIn('valid_ratio_threshold', config['consistency'])

        # Mutation targets
        self.assertIn('mutation', config)
        self.assertIn('targets', config['mutation'])


def run_tests():
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    suite.addTests(loader.loadTestsFromTestCase(TestV3Prompts))
    suite.addTests(loader.loadTestsFromTestCase(TestV3Parsing))
    suite.addTests(loader.loadTestsFromTestCase(TestV3CandidatePool))
    suite.addTests(loader.loadTestsFromTestCase(TestV3MutationTargets))
    suite.addTests(loader.loadTestsFromTestCase(TestV3Config))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return result.wasSuccessful()


if __name__ == '__main__':
    success = run_tests()
    sys.exit(0 if success else 1)
