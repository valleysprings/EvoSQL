"""
Unit Tests for Self-Evolve Framework.

This is the main test runner that runs all tests:
- test_v1_rsa.py: V1 RSA tests
- test_v2_exec.py: V2 Execution-based tests
- test_v3_hybrid.py: V3 Hybrid tests
- test_code_quality.py: Code quality tests

Run all tests:
    python src/tests/test_self_evolve.py

Run with coverage:
    pip install coverage
    coverage run src/tests/test_self_evolve.py
    coverage report -m
    coverage html  # For HTML report

Run specific test file:
    python src/tests/test_v1_rsa.py
    python src/tests/test_v2_exec.py
    python src/tests/test_v3_hybrid.py
    python src/tests/test_code_quality.py
"""

import os
import sys
import unittest

# Add paths for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../self_evolve'))

# Import all test classes
from tests.test_v1_rsa import (
    TestV1Prompts,
    TestV1Selection,
    TestV1ContextWindow,
    TestV1Config,
)

from tests.test_v2_exec import (
    TestV2Prompts,
    TestV2Selection,
    TestV2ExecInfo,
    TestV2Config,
)

from tests.test_v3_hybrid import (
    TestV3Prompts,
    TestV3Parsing,
    TestV3CandidatePool,
    TestV3MutationTargets,
    TestV3Config,
)

from tests.test_code_quality import (
    TestNoHardcodedTruncation,
    TestPromptCompleteness,
    TestNoFallbackIssues,
    TestDebugOptions,
    TestAllArgparserOptions,
    TestConfigNoHardcode,
)


def run_tests(verbosity=2):
    """Run all tests with specified verbosity."""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # =====================================================
    # V1 RSA Tests
    # =====================================================
    print("\n" + "="*60)
    print("V1 RSA Tests")
    print("="*60)
    suite.addTests(loader.loadTestsFromTestCase(TestV1Prompts))
    suite.addTests(loader.loadTestsFromTestCase(TestV1Selection))
    suite.addTests(loader.loadTestsFromTestCase(TestV1ContextWindow))
    suite.addTests(loader.loadTestsFromTestCase(TestV1Config))

    # =====================================================
    # V2 Execution-Based Tests
    # =====================================================
    print("\n" + "="*60)
    print("V2 Execution-Based Tests")
    print("="*60)
    suite.addTests(loader.loadTestsFromTestCase(TestV2Prompts))
    suite.addTests(loader.loadTestsFromTestCase(TestV2Selection))
    suite.addTests(loader.loadTestsFromTestCase(TestV2ExecInfo))
    suite.addTests(loader.loadTestsFromTestCase(TestV2Config))

    # =====================================================
    # V3 Hybrid Tests
    # =====================================================
    print("\n" + "="*60)
    print("V3 Hybrid Tests")
    print("="*60)
    suite.addTests(loader.loadTestsFromTestCase(TestV3Prompts))
    suite.addTests(loader.loadTestsFromTestCase(TestV3Parsing))
    suite.addTests(loader.loadTestsFromTestCase(TestV3CandidatePool))
    suite.addTests(loader.loadTestsFromTestCase(TestV3MutationTargets))
    suite.addTests(loader.loadTestsFromTestCase(TestV3Config))

    # =====================================================
    # Code Quality Tests
    # =====================================================
    print("\n" + "="*60)
    print("Code Quality Tests")
    print("="*60)
    suite.addTests(loader.loadTestsFromTestCase(TestNoHardcodedTruncation))
    suite.addTests(loader.loadTestsFromTestCase(TestPromptCompleteness))
    suite.addTests(loader.loadTestsFromTestCase(TestNoFallbackIssues))
    suite.addTests(loader.loadTestsFromTestCase(TestDebugOptions))
    suite.addTests(loader.loadTestsFromTestCase(TestAllArgparserOptions))
    suite.addTests(loader.loadTestsFromTestCase(TestConfigNoHardcode))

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
        for test, traceback in result.failures:
            print(f"  - {test}")

    if result.errors:
        print("\nError tests:")
        for test, traceback in result.errors:
            print(f"  - {test}")

    print("="*60)

    return result.wasSuccessful()


def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(description='Run Self-Evolve unit tests')
    parser.add_argument('-v', '--verbose', type=int, default=2,
                       help='Verbosity level (0-2)')
    parser.add_argument('--v1', action='store_true', help='Run only V1 tests')
    parser.add_argument('--v2', action='store_true', help='Run only V2 tests')
    parser.add_argument('--v3', action='store_true', help='Run only V3 tests')
    parser.add_argument('--quality', action='store_true', help='Run only code quality tests')

    args = parser.parse_args()

    # If specific tests requested
    if args.v1 or args.v2 or args.v3 or args.quality:
        loader = unittest.TestLoader()
        suite = unittest.TestSuite()

        if args.v1:
            suite.addTests(loader.loadTestsFromTestCase(TestV1Prompts))
            suite.addTests(loader.loadTestsFromTestCase(TestV1Selection))
            suite.addTests(loader.loadTestsFromTestCase(TestV1ContextWindow))
            suite.addTests(loader.loadTestsFromTestCase(TestV1Config))

        if args.v2:
            suite.addTests(loader.loadTestsFromTestCase(TestV2Prompts))
            suite.addTests(loader.loadTestsFromTestCase(TestV2Selection))
            suite.addTests(loader.loadTestsFromTestCase(TestV2ExecInfo))
            suite.addTests(loader.loadTestsFromTestCase(TestV2Config))

        if args.v3:
            suite.addTests(loader.loadTestsFromTestCase(TestV3Prompts))
            suite.addTests(loader.loadTestsFromTestCase(TestV3Parsing))
            suite.addTests(loader.loadTestsFromTestCase(TestV3CandidatePool))
            suite.addTests(loader.loadTestsFromTestCase(TestV3MutationTargets))
            suite.addTests(loader.loadTestsFromTestCase(TestV3Config))

        if args.quality:
            suite.addTests(loader.loadTestsFromTestCase(TestNoHardcodedTruncation))
            suite.addTests(loader.loadTestsFromTestCase(TestPromptCompleteness))
            suite.addTests(loader.loadTestsFromTestCase(TestNoFallbackIssues))
            suite.addTests(loader.loadTestsFromTestCase(TestDebugOptions))
            suite.addTests(loader.loadTestsFromTestCase(TestAllArgparserOptions))
            suite.addTests(loader.loadTestsFromTestCase(TestConfigNoHardcode))

        runner = unittest.TextTestRunner(verbosity=args.verbose)
        result = runner.run(suite)
        sys.exit(0 if result.wasSuccessful() else 1)
    else:
        # Run all tests
        success = run_tests(verbosity=args.verbose)
        sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
