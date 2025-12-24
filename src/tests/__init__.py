"""
Unit tests for SQL-R2 Self-Evolve framework.

Test Files:
- test_self_evolve.py: Main runner for all tests
- test_v1_rsa.py: V1 RSA (Random Sample Aggregation) tests
- test_v2_exec.py: V2 Execution-based tests
- test_v3_hybrid.py: V3 Hybrid (mutation + verifier) tests
- test_code_quality.py: Code quality tests (no hardcoding, complete prompts, etc.)

Run all tests:
    cd SQL-R2
    PYTHONPATH="$PWD/src:$PWD/src/self-evolve:$PYTHONPATH" python src/tests/test_self_evolve.py

Run specific version:
    python src/tests/test_self_evolve.py --v1
    python src/tests/test_self_evolve.py --v2
    python src/tests/test_self_evolve.py --v3
    python src/tests/test_self_evolve.py --quality

Run with coverage:
    pip install coverage
    coverage run src/tests/test_self_evolve.py
    coverage report -m
    coverage html

Run single test file:
    python src/tests/test_v1_rsa.py
    python src/tests/test_v2_exec.py
    python src/tests/test_v3_hybrid.py
    python src/tests/test_code_quality.py
"""
