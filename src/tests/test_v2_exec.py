"""
Unit Tests for V2 Execution-Based Self-Evolve.

Run with: python src/tests/test_v2_exec.py
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../self_evolve'))


class TestV2Prompts(unittest.TestCase):
    """Test V2 prompt templates."""

    def setUp(self):
        self.test_question = """Database Schema:
CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, age INTEGER);
CREATE TABLE orders (id INTEGER, user_id INTEGER, amount REAL);

Question: Find all users who have placed orders over $100"""

    def test_elicit_prompt(self):
        """Test V2 elicit prompt generation."""
        from prompt.v2_exec import build_elicit_prompt, SQL_ELICIT_SYSTEM

        prompt = build_elicit_prompt(self.test_question)

        self.assertIsInstance(prompt, str)
        self.assertGreater(len(prompt), 100)
        self.assertIn("users", prompt.lower())

    def test_aggregation_prompt_with_exec_info(self):
        """Test V2 aggregation prompt with execution info."""
        from prompt.v2_exec import build_aggregation_prompt

        candidates = [
            {
                'sql': "SELECT * FROM users",
                'exec_info': {'syntax_valid': True, 'has_result': True, 'num_rows': 5}
            },
            {
                'sql': "SELECT name FROM users WHERE 1=0",
                'exec_info': {'syntax_valid': True, 'has_result': False, 'num_rows': 0}
            },
        ]

        prompt = build_aggregation_prompt(self.test_question, candidates)

        self.assertIsInstance(prompt, str)
        # Should mention execution info
        self.assertTrue(
            'result' in prompt.lower() or
            'execution' in prompt.lower() or
            'row' in prompt.lower()
        )

    def test_aggregation_prompt_with_errors(self):
        """Test V2 aggregation prompt with error candidates."""
        from prompt.v2_exec import build_aggregation_prompt

        candidates = [
            {
                'sql': "SELEC * FROM users",  # Syntax error
                'exec_info': {'syntax_valid': False, 'error_msg': 'near "SELEC": syntax error'}
            },
            {
                'sql': "SELECT * FROM nonexistent",
                'exec_info': {'syntax_valid': False, 'error_msg': 'no such table: nonexistent'}
            },
        ]

        prompt = build_aggregation_prompt(self.test_question, candidates)

        self.assertIsInstance(prompt, str)
        # Should include error info
        self.assertTrue('error' in prompt.lower() or 'invalid' in prompt.lower())

    def test_aggregation_prompt_mixed_validity(self):
        """Test V2 aggregation prompt with mixed valid/invalid candidates."""
        from prompt.v2_exec import build_aggregation_prompt

        candidates = [
            {'sql': "SELECT * FROM users", 'exec_info': {'syntax_valid': True, 'has_result': True}},
            {'sql': "SELECT name FROM users", 'exec_info': {'syntax_valid': True, 'has_result': True}},
            {'sql': "SELEC * FROM users", 'exec_info': {'syntax_valid': False}},
            {'sql': "SELECT * FROM x WHERE 1=0", 'exec_info': {'syntax_valid': True, 'has_result': False}},
        ]

        prompt = build_aggregation_prompt(self.test_question, candidates)

        self.assertIsInstance(prompt, str)
        self.assertGreater(len(prompt), 200)


class TestV2Selection(unittest.TestCase):
    """Test V2 execution-based selection strategies."""

    def test_best_first_selection(self):
        """Test best-first selection strategy."""
        candidates = [
            {'sql': 'SQL1', 'syntax_valid': False},  # Invalid
            {'sql': 'SQL2', 'syntax_valid': True, 'has_result': False, 'timeout': True},  # Timeout
            {'sql': 'SQL3', 'syntax_valid': True, 'has_result': False},  # Empty
            {'sql': 'SQL4', 'syntax_valid': True, 'has_result': True, 'num_rows': 5},  # Best
            {'sql': 'SQL5', 'syntax_valid': True, 'has_result': True, 'num_rows': 10},  # Best (more rows)
        ]

        # Sort by (has_result, syntax_valid, num_rows) - best_first strategy
        def sort_key(c):
            if c.get('has_result'):
                return (3, c.get('num_rows', 0))
            elif c.get('syntax_valid'):
                return (2, 0)
            elif c.get('timeout'):
                return (1, 0)
            else:
                return (0, 0)

        sorted_cands = sorted(candidates, key=sort_key, reverse=True)
        top3 = sorted_cands[:3]

        # Top should be candidates with has_result=True
        self.assertEqual(top3[0]['sql'], 'SQL5')  # 10 rows
        self.assertEqual(top3[1]['sql'], 'SQL4')  # 5 rows

    def test_diverse_selection(self):
        """Test diverse selection strategy."""
        candidates = [
            {'sql': 'SQL1', 'syntax_valid': True, 'has_result': True},
            {'sql': 'SQL2', 'syntax_valid': True, 'has_result': True},
            {'sql': 'SQL3', 'syntax_valid': True, 'has_result': False},  # Empty
            {'sql': 'SQL4', 'syntax_valid': False},  # Error
        ]

        # Diverse strategy: mix of successful + failed
        successful = [c for c in candidates if c.get('has_result')]
        valid_empty = [c for c in candidates if c.get('syntax_valid') and not c.get('has_result')]
        failed = [c for c in candidates if not c.get('syntax_valid')]

        self.assertEqual(len(successful), 2)
        self.assertEqual(len(valid_empty), 1)
        self.assertEqual(len(failed), 1)


class TestV2ExecInfo(unittest.TestCase):
    """Test V2 execution info processing."""

    def test_exec_info_structure(self):
        """Test expected exec_info structure."""
        valid_exec_info = {
            'sql': 'SELECT * FROM users',
            'syntax_valid': True,
            'has_result': True,
            'num_rows': 5,
            'result': [(1, 'Alice'), (2, 'Bob')],
        }

        self.assertIn('sql', valid_exec_info)
        self.assertIn('syntax_valid', valid_exec_info)
        self.assertIn('has_result', valid_exec_info)
        self.assertTrue(valid_exec_info['syntax_valid'])
        self.assertTrue(valid_exec_info['has_result'])

    def test_error_exec_info(self):
        """Test error exec_info structure."""
        error_exec_info = {
            'sql': 'SELEC * FROM users',
            'syntax_valid': False,
            'has_result': False,
            'error_msg': 'near "SELEC": syntax error',
        }

        self.assertFalse(error_exec_info['syntax_valid'])
        self.assertFalse(error_exec_info['has_result'])
        self.assertIn('error_msg', error_exec_info)

    def test_timeout_exec_info(self):
        """Test timeout exec_info structure."""
        timeout_exec_info = {
            'sql': 'SELECT * FROM huge_table',
            'syntax_valid': True,
            'has_result': False,
            'timeout': True,
        }

        self.assertTrue(timeout_exec_info.get('timeout'))


class TestV2Config(unittest.TestCase):
    """Test V2-specific configuration."""

    def test_v2_method_args(self):
        """Test V2 method arguments."""
        expected = '--method v2'
        self.assertIn('--method', expected)
        self.assertIn('v2', expected)

    def test_v2_argparser(self):
        """Test V2 argument parsing."""
        import argparse

        parser = argparse.ArgumentParser()
        parser.add_argument("--method", type=str, default="v2", choices=["v1", "v2", "v3"])
        parser.add_argument("--selection-strategy", type=str, default="best_first",
                          choices=["best_first", "diverse"])
        parser.add_argument("--exec-timeout", type=float, default=30.0)

        args = parser.parse_args(['--method', 'v2', '--selection-strategy', 'diverse'])
        self.assertEqual(args.method, 'v2')
        self.assertEqual(args.selection_strategy, 'diverse')


def run_tests():
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    suite.addTests(loader.loadTestsFromTestCase(TestV2Prompts))
    suite.addTests(loader.loadTestsFromTestCase(TestV2Selection))
    suite.addTests(loader.loadTestsFromTestCase(TestV2ExecInfo))
    suite.addTests(loader.loadTestsFromTestCase(TestV2Config))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return result.wasSuccessful()


if __name__ == '__main__':
    success = run_tests()
    sys.exit(0 if success else 1)
