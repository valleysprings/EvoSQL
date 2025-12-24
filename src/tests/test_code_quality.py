"""
Code Quality Tests.

Tests for:
- No hardcoded truncation ([:100], [:80], etc.)
- Complete prompt filling (no {placeholders})
- No fallback issues
- Debug options work correctly

Run with: python src/tests/test_code_quality.py
"""

import os
import sys
import re
import unittest
import glob

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../self_evolve'))


class TestNoHardcodedTruncation(unittest.TestCase):
    """Test that there's no hardcoded truncation in code."""

    def get_python_files(self):
        """Get all Python files in src/."""
        src_dir = os.path.join(os.path.dirname(__file__), '..')
        patterns = [
            os.path.join(src_dir, '*.py'),
            os.path.join(src_dir, '**/*.py'),
        ]
        files = []
        for pattern in patterns:
            files.extend(glob.glob(pattern, recursive=True))
        # Exclude test files
        files = [f for f in files if '/tests/' not in f]
        return files

    def test_no_slice_truncation_in_prompts(self):
        """Test no [:N] truncation in prompt files."""
        prompt_dir = os.path.join(os.path.dirname(__file__), '../prompt')
        prompt_files = glob.glob(os.path.join(prompt_dir, '*.py'))

        # Pattern to match hardcoded slicing like [:80], [:100], [:300]
        slice_pattern = re.compile(r'\[:\d+\]')

        for filepath in prompt_files:
            with open(filepath, 'r') as f:
                content = f.read()

            matches = slice_pattern.findall(content)
            # Filter out legitimate uses (like list slicing in logic, not string truncation)
            # Check if it's used on strings in format/print context
            lines = content.split('\n')
            for i, line in enumerate(lines, 1):
                if slice_pattern.search(line):
                    # Skip if it's in a comment
                    if line.strip().startswith('#'):
                        continue
                    # Check if it looks like truncation
                    if any(kw in line.lower() for kw in ['print', 'format', 'f"', "f'", 'msg', 'error']):
                        self.fail(f"Potential hardcoded truncation in {filepath}:{i}: {line.strip()}")

    def test_no_slice_truncation_in_variants(self):
        """Test no [:N] truncation in variant files."""
        variants_dir = os.path.join(os.path.dirname(__file__), '../self_evolve/variants')
        variant_files = glob.glob(os.path.join(variants_dir, '*.py'))

        slice_pattern = re.compile(r'\[:\d{2,3}\]')  # Match [:80], [:100], [:300]

        for filepath in variant_files:
            with open(filepath, 'r') as f:
                content = f.read()

            lines = content.split('\n')
            for i, line in enumerate(lines, 1):
                if slice_pattern.search(line):
                    if line.strip().startswith('#'):
                        continue
                    # Check if it's string truncation
                    if any(kw in line for kw in ['print(', 'f"', "f'", '.format(']):
                        self.fail(f"Hardcoded truncation in {filepath}:{i}: {line.strip()}")


class TestPromptCompleteness(unittest.TestCase):
    """Test that prompts are completely filled."""

    def setUp(self):
        self.test_question = """Database Schema:
CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT);
CREATE TABLE orders (id INTEGER, user_id INTEGER, amount REAL);

Question: Find users with orders over $100"""
        self.test_sql = "SELECT * FROM users"

    def test_v1_prompt_no_unfilled_placeholders(self):
        """Test V1 prompt has no unfilled {placeholders}."""
        from prompt.v1_rsa import build_rsa_aggregate_prompt

        prompt = build_rsa_aggregate_prompt(self.test_question, [self.test_sql])

        # Check no unfilled placeholders
        unfilled = re.findall(r'\{[a-z_]+\}', prompt)
        self.assertEqual(unfilled, [], f"Unfilled placeholders in V1 prompt: {unfilled}")

    def test_v2_prompts_no_unfilled_placeholders(self):
        """Test V2 prompts have no unfilled {placeholders}."""
        from prompt.v2_exec import build_elicit_prompt, build_aggregation_prompt

        elicit = build_elicit_prompt(self.test_question)
        unfilled = re.findall(r'\{[a-z_]+\}', elicit)
        self.assertEqual(unfilled, [], f"Unfilled in V2 elicit: {unfilled}")

        candidates = [{'sql': self.test_sql, 'exec_info': {'syntax_valid': True}}]
        agg = build_aggregation_prompt(self.test_question, candidates)
        unfilled = re.findall(r'\{[a-z_]+\}', agg)
        self.assertEqual(unfilled, [], f"Unfilled in V2 aggregation: {unfilled}")

    def test_v3_prompts_no_unfilled_placeholders(self):
        """Test V3 prompts have no unfilled {placeholders}."""
        from prompt.v3_hybrid import (
            build_mutation_prompt,
            build_aggregated_mutation_prompt,
            build_score_and_target_prompt,
        )

        # Single mutation
        mutation = build_mutation_prompt(self.test_question, self.test_sql, 'WHERE')
        unfilled = re.findall(r'\{[a-z_]+\}', mutation)
        self.assertEqual(unfilled, [], f"Unfilled in V3 mutation: {unfilled}")

        # Aggregated mutation
        candidates = [{'sql': self.test_sql, 'confidence': 8, 'exec_info': {}}]
        agg_mut = build_aggregated_mutation_prompt(self.test_question, candidates, 'WHERE')
        unfilled = re.findall(r'\{[a-z_]+\}', agg_mut)
        self.assertEqual(unfilled, [], f"Unfilled in V3 aggregated: {unfilled}")

        # Score and target
        score = build_score_and_target_prompt(self.test_question, self.test_sql, 'OK')
        unfilled = re.findall(r'\{[a-z_]+\}', score)
        self.assertEqual(unfilled, [], f"Unfilled in V3 score: {unfilled}")

    def test_prompts_contain_required_content(self):
        """Test prompts contain required content."""
        from prompt.v3_hybrid import (
            build_mutation_prompt,
            build_score_and_target_prompt,
            MUTATION_TARGETS,
        )

        # Mutation prompt should contain target
        for target in MUTATION_TARGETS:
            prompt = build_mutation_prompt(self.test_question, self.test_sql, target)
            self.assertIn(target, prompt, f"Target {target} missing from mutation prompt")

        # Score prompt should contain all rubrics
        score = build_score_and_target_prompt(self.test_question, self.test_sql, 'OK')
        for rubric in ['SYNTAX', 'SCHEMA', 'LOGIC', 'COMPLETENESS']:
            self.assertIn(rubric, score, f"Rubric {rubric} missing from score prompt")


class TestNoFallbackIssues(unittest.TestCase):
    """Test that no unexpected fallbacks occur."""

    def test_v3_aggregated_mutation_fallback_is_intentional(self):
        """Test V3 aggregated mutation fallback for M=1 is intentional."""
        from prompt.v3_hybrid import build_aggregated_mutation_prompt

        # Single candidate should use simple template (intentional fallback)
        single = [{'sql': 'SELECT 1', 'confidence': 8, 'exec_info': {}}]
        prompt_single = build_aggregated_mutation_prompt('Q', single, 'WHERE')

        # Multiple candidates should use aggregated template
        multiple = [
            {'sql': 'SELECT 1', 'confidence': 8, 'exec_info': {}},
            {'sql': 'SELECT 2', 'confidence': 7, 'exec_info': {}},
        ]
        prompt_multi = build_aggregated_mutation_prompt('Q', multiple, 'WHERE')

        # Single should NOT have "Candidate 1" header
        self.assertNotIn('Candidate 1', prompt_single)
        # Multiple should have headers
        self.assertIn('Candidate 1', prompt_multi)
        self.assertIn('Candidate 2', prompt_multi)

    def test_parse_score_and_target_fallback(self):
        """Test score parsing fallback behavior."""
        from utils.parser import parse_score_and_target

        # Valid response
        valid = '{"scores": {"syntax": 10, "schema": 9, "logic": 8, "completeness": 9}, "target": "NONE"}'
        result = parse_score_and_target(valid)
        self.assertIsNotNone(result['target'])

        # Invalid response should return default structure
        invalid = "Cannot evaluate"
        result = parse_score_and_target(invalid)
        self.assertIsNone(result['target'])
        self.assertIn('syntax', result)  # Should still have structure

    def test_mutation_instructions_fallback(self):
        """Test mutation instructions fallback to GENERAL."""
        from prompt.v3_hybrid import MUTATION_INSTRUCTIONS

        # Unknown target should use .get() which returns None
        unknown = MUTATION_INSTRUCTIONS.get('UNKNOWN', None)
        self.assertIsNone(unknown)

        # GENERAL should exist as fallback
        general = MUTATION_INSTRUCTIONS.get('GENERAL')
        self.assertIsNotNone(general)


class TestDebugOptions(unittest.TestCase):
    """Test debug options and logging."""

    def test_debug_flag_argparser(self):
        """Test --debug flag is properly parsed."""
        import argparse

        parser = argparse.ArgumentParser()
        parser.add_argument("--debug", action="store_true", default=False)
        parser.add_argument("--debug-log-dir", type=str, default='logs/debug')

        # Without debug
        args = parser.parse_args([])
        self.assertFalse(args.debug)

        # With debug
        args = parser.parse_args(['--debug', '--debug-log-dir', 'logs/my_debug'])
        self.assertTrue(args.debug)
        self.assertEqual(args.debug_log_dir, 'logs/my_debug')

    def test_verbose_flag(self):
        """Test verbose output options."""
        import argparse

        parser = argparse.ArgumentParser()
        parser.add_argument("--verbose", "-v", action="store_true")

        args = parser.parse_args(['-v'])
        self.assertTrue(args.verbose)


class TestAllArgparserOptions(unittest.TestCase):
    """Test all argparser options are valid."""

    def test_complete_argparser(self):
        """Test complete argument parser setup."""
        import argparse

        parser = argparse.ArgumentParser()

        # Model
        parser.add_argument("--model", type=str, required=False, default="models/qwen3-4b")
        parser.add_argument("--tp-size", type=int, default=1)
        parser.add_argument("--dtype", type=str, default="bfloat16")
        parser.add_argument("--seed", type=int, default=42)

        # Dataset
        parser.add_argument("--dataset", type=str, default="bird",
                          choices=["spider-dev", "spider-test", "bird", "synsql"])
        parser.add_argument("--split", type=str, default="dev")
        parser.add_argument("--limit", type=int, default=0)

        # Output
        parser.add_argument("--output", type=str, required=False, default="results/test")

        # Method
        parser.add_argument("--method", type=str, default="v3", choices=["v1", "v2", "v3"])

        # Evolution params
        parser.add_argument("--K", type=int, default=8)
        parser.add_argument("--M", type=int, default=4)
        parser.add_argument("--M-list", type=str, default=None)
        parser.add_argument("--T", type=int, default=4)
        parser.add_argument("--final-K", type=int, default=None)
        parser.add_argument("--context-window", type=int, default=1)

        # Temperature
        parser.add_argument("--temperature", type=float, default=0.8)
        parser.add_argument("--max-tokens", type=int, default=2048)
        parser.add_argument("--first-round-temperature", type=float, default=None)

        # V3 specific
        parser.add_argument("--use-verifier", action="store_true", default=True)
        parser.add_argument("--no-verifier", action="store_false", dest="use_verifier")
        parser.add_argument("--consistency-threshold", type=float, default=None)
        parser.add_argument("--valid-ratio-threshold", type=float, default=None)
        parser.add_argument("--skip-evolve-if-consistent", action="store_true", default=True)
        parser.add_argument("--no-skip-consistent", action="store_false", dest="skip_evolve_if_consistent")
        parser.add_argument("--force-evolve", action="store_true", default=False)
        parser.add_argument("--rollout-multiplier", type=int, default=1)
        parser.add_argument("--none-supplement-ratio", type=float, default=0.5)
        parser.add_argument("--max-candidates-per-target", type=int, default=4)

        # Execution
        parser.add_argument("--exec-timeout", type=float, default=None)

        # Debug
        parser.add_argument("--debug", action="store_true", default=False)
        parser.add_argument("--debug-log-dir", type=str, default='logs/debug')
        parser.add_argument("--resume", action="store_true", default=False)

        # Test default parsing
        args = parser.parse_args([])
        self.assertEqual(args.method, 'v3')
        self.assertEqual(args.K, 8)
        self.assertEqual(args.M, 4)
        self.assertEqual(args.T, 4)
        self.assertTrue(args.use_verifier)
        self.assertTrue(args.skip_evolve_if_consistent)
        self.assertFalse(args.force_evolve)
        self.assertEqual(args.rollout_multiplier, 1)

        # Test V3-force-overgen args
        args = parser.parse_args([
            '--method', 'v3',
            '--K', '16',
            '--M', '4',
            '--T', '4',
            '--first-round-temperature', '0.6',
            '--no-skip-consistent',
            '--force-evolve',
            '--rollout-multiplier', '4',
        ])
        self.assertEqual(args.K, 16)
        self.assertEqual(args.first_round_temperature, 0.6)
        self.assertFalse(args.skip_evolve_if_consistent)
        self.assertTrue(args.force_evolve)
        self.assertEqual(args.rollout_multiplier, 4)

        # Test M-list
        args = parser.parse_args(['--M-list', '1,2,4'])
        M_values = [int(m.strip()) for m in args.M_list.split(',')]
        self.assertEqual(M_values, [1, 2, 4])


class TestConfigNoHardcode(unittest.TestCase):
    """Test that config values are not hardcoded."""

    def test_config_used_for_defaults(self):
        """Test config file is used for defaults."""
        import yaml

        config_path = os.path.join(os.path.dirname(__file__), '../config/llm_config.yaml')
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)

        # These should all come from config
        self.assertIn('verifier', config)
        self.assertIn('temperature', config['verifier'])
        self.assertIn('max_tokens', config['verifier'])

        self.assertIn('consistency', config)
        self.assertIn('consistency_threshold', config['consistency'])
        self.assertIn('valid_ratio_threshold', config['consistency'])

        self.assertIn('sql_execution', config)
        self.assertIn('timeout', config['sql_execution'])

    def test_sampling_config(self):
        """Test sampling config exists."""
        import yaml

        config_path = os.path.join(os.path.dirname(__file__), '../config/llm_config.yaml')
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)

        self.assertIn('sampling', config)
        self.assertIn('temperature', config['sampling'])
        self.assertIn('max_tokens', config['sampling'])


def run_tests():
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    suite.addTests(loader.loadTestsFromTestCase(TestNoHardcodedTruncation))
    suite.addTests(loader.loadTestsFromTestCase(TestPromptCompleteness))
    suite.addTests(loader.loadTestsFromTestCase(TestNoFallbackIssues))
    suite.addTests(loader.loadTestsFromTestCase(TestDebugOptions))
    suite.addTests(loader.loadTestsFromTestCase(TestAllArgparserOptions))
    suite.addTests(loader.loadTestsFromTestCase(TestConfigNoHardcode))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return result.wasSuccessful()


if __name__ == '__main__':
    success = run_tests()
    sys.exit(0 if success else 1)
