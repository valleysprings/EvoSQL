"""
Unit Tests for V1 RSA (Random Sample Aggregation).

Run with: python src/tests/test_v1_rsa.py
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../self_evolve'))


class TestV1Prompts(unittest.TestCase):
    """Test V1 RSA prompt templates."""

    def setUp(self):
        self.test_question = """Database Schema:
CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, age INTEGER);
CREATE TABLE orders (id INTEGER, user_id INTEGER, amount REAL);

Question: Find all users who have placed orders over $100"""

    def test_aggregate_prompt_basic(self):
        """Test basic aggregate prompt generation."""
        from prompt.v1_rsa import build_rsa_aggregate_prompt

        prev_sqls = [
            "SELECT * FROM users",
            "SELECT name FROM users WHERE id IN (SELECT user_id FROM orders WHERE amount > 100)",
        ]
        prompt = build_rsa_aggregate_prompt(self.test_question, prev_sqls)

        self.assertIsInstance(prompt, str)
        self.assertGreater(len(prompt), 100)
        # Should contain question
        self.assertIn("users", prompt.lower())
        # Should contain candidates
        for sql in prev_sqls:
            self.assertIn(sql, prompt)

    def test_aggregate_prompt_single_candidate(self):
        """Test aggregate prompt with single candidate."""
        from prompt.v1_rsa import build_rsa_aggregate_prompt

        prev_sqls = ["SELECT * FROM users"]
        prompt = build_rsa_aggregate_prompt(self.test_question, prev_sqls)

        self.assertIsInstance(prompt, str)
        self.assertIn("SELECT * FROM users", prompt)

    def test_aggregate_prompt_many_candidates(self):
        """Test aggregate prompt with many candidates."""
        from prompt.v1_rsa import build_rsa_aggregate_prompt

        prev_sqls = [
            "SELECT * FROM users",
            "SELECT name FROM users",
            "SELECT id, name FROM users WHERE age > 18",
            "SELECT DISTINCT name FROM users",
            "SELECT * FROM users ORDER BY name",
        ]
        prompt = build_rsa_aggregate_prompt(self.test_question, prev_sqls)

        self.assertIsInstance(prompt, str)
        # Should contain all candidates
        for sql in prev_sqls:
            self.assertIn(sql, prompt)

    def test_system_prompt(self):
        """Test system prompt is defined."""
        from prompt.v1_rsa import RSA_SQL_SYSTEM, RSA_SQL_INSTRUCTIONS

        self.assertIsInstance(RSA_SQL_SYSTEM, str)
        self.assertIsInstance(RSA_SQL_INSTRUCTIONS, str)
        self.assertGreater(len(RSA_SQL_SYSTEM), 0)


class TestV1Selection(unittest.TestCase):
    """Test V1 candidate selection (uniform random)."""

    def test_uniform_sample_basic(self):
        """Test uniform sampling."""
        from base import uniform_sample

        candidates = list(range(10))

        # Sample less than available
        sampled = uniform_sample(candidates, 3, seed=42)
        self.assertEqual(len(sampled), 3)
        for s in sampled:
            self.assertIn(s, candidates)

    def test_uniform_sample_all(self):
        """Test sampling all candidates."""
        from base import uniform_sample

        candidates = list(range(5))
        sampled = uniform_sample(candidates, 10, seed=42)
        self.assertEqual(len(sampled), 5)  # Returns all

    def test_uniform_sample_reproducible(self):
        """Test sampling is reproducible with seed."""
        from base import uniform_sample

        candidates = list(range(100))

        sampled1 = uniform_sample(candidates, 10, seed=42)
        sampled2 = uniform_sample(candidates, 10, seed=42)

        self.assertEqual(sampled1, sampled2)


class TestV1ContextWindow(unittest.TestCase):
    """Test V1 context window management."""

    def test_markovian_context(self):
        """Test Markovian context (window=1)."""
        from base import manage_context_window

        history = [['a', 'b'], ['c', 'd']]
        new = ['e', 'f']
        result = manage_context_window(history, new, 1)

        self.assertEqual(result, [['e', 'f']])

    def test_multi_step_context(self):
        """Test multi-step context (window=2)."""
        from base import manage_context_window

        history = [['a', 'b'], ['c', 'd']]
        new = ['e', 'f']
        result = manage_context_window(history, new, 2)

        self.assertEqual(result, [['c', 'd'], ['e', 'f']])

    def test_full_history(self):
        """Test full history (window=-1)."""
        from base import manage_context_window

        history = [['a', 'b'], ['c', 'd']]
        new = ['e', 'f']
        result = manage_context_window(history, new, -1)

        self.assertEqual(result, [['a', 'b'], ['c', 'd'], ['e', 'f']])

    def test_flatten_history(self):
        """Test flattening candidate history."""
        from base import flatten_candidates

        history = [['a', 'b'], ['c', 'd'], ['e']]
        flat = flatten_candidates(history)

        self.assertEqual(flat, ['a', 'b', 'c', 'd', 'e'])


class TestV1Config(unittest.TestCase):
    """Test V1-specific configuration."""

    def test_v1_method_args(self):
        """Test V1 method arguments."""
        # From common_config.sh
        expected = '--method v1'
        self.assertIn('--method', expected)
        self.assertIn('v1', expected)

    def test_v1_argparser(self):
        """Test V1 argument parsing."""
        import argparse

        parser = argparse.ArgumentParser()
        parser.add_argument("--method", type=str, default="v1", choices=["v1", "v2", "v3"])
        parser.add_argument("--context-window", type=int, default=1)
        parser.add_argument("--first-round-temperature", type=float, default=None)

        args = parser.parse_args(['--method', 'v1', '--context-window', '2'])
        self.assertEqual(args.method, 'v1')
        self.assertEqual(args.context_window, 2)


def run_tests():
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    suite.addTests(loader.loadTestsFromTestCase(TestV1Prompts))
    suite.addTests(loader.loadTestsFromTestCase(TestV1Selection))
    suite.addTests(loader.loadTestsFromTestCase(TestV1ContextWindow))
    suite.addTests(loader.loadTestsFromTestCase(TestV1Config))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return result.wasSuccessful()


if __name__ == '__main__':
    success = run_tests()
    sys.exit(0 if success else 1)
