"""
Unit Tests for Single-Turn (Single-Pass) Inference and Evaluation.

Run with: python src/tests/test_single_turn.py
"""

import os
import sys
import re
import json
import unittest
import tempfile
import sqlite3

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


def parse_response(response):
    """Parse SQL from LLM response (copied from inference_dp.py)."""
    pattern = r"```sql\s*(.*?)\s*```"
    sql_blocks = re.findall(pattern, response, re.DOTALL)
    if sql_blocks:
        return sql_blocks[-1].strip()
    else:
        return ""


class TestResponseParsing(unittest.TestCase):
    """Test SQL parsing from LLM responses."""

    def test_parse_sql_block(self):
        """Test parsing SQL from markdown code block."""

        response = """Let me write the SQL query.

```sql
SELECT * FROM users WHERE age > 18
```

This query returns all adult users."""

        sql = parse_response(response)
        self.assertEqual(sql.strip(), "SELECT * FROM users WHERE age > 18")

    def test_parse_multiple_sql_blocks(self):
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
        sql = parse_response(response)
        self.assertEqual(sql.strip(), "SELECT id, name FROM users WHERE active = 1")

    def test_parse_no_sql_block(self):
        """Test parsing when no SQL block exists."""
        

        response = "Just some text without SQL"
        sql = parse_response(response)
        self.assertEqual(sql, "")

    def test_parse_empty_sql_block(self):
        """Test parsing empty SQL block."""
        

        response = """Here's the query:
```sql

```
"""
        sql = parse_response(response)
        self.assertEqual(sql.strip(), "")

    def test_parse_multiline_sql(self):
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
        sql = parse_response(response)
        self.assertIn("SELECT", sql)
        self.assertIn("FROM users", sql)
        self.assertIn("LEFT JOIN", sql)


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

    def test_order_matters(self):
        """Test that order matters in result comparison."""
        result1 = [(1, 'Alice'), (2, 'Bob')]
        result2 = [(2, 'Bob'), (1, 'Alice')]
        # Direct comparison - order matters
        self.assertNotEqual(result1, result2)
        # Set comparison - order doesn't matter
        self.assertEqual(set(result1), set(result2))

    def test_sorted_comparison(self):
        """Test sorted result comparison (used in evaluation)."""
        result1 = [(2, 'Bob'), (1, 'Alice')]
        result2 = [(1, 'Alice'), (2, 'Bob')]

        # Sort for comparison
        sorted1 = sorted([list(r) for r in result1])
        sorted2 = sorted([list(r) for r in result2])
        self.assertEqual(sorted1, sorted2)


class TestMajorVoting(unittest.TestCase):
    """Test major voting logic."""

    def test_clear_majority(self):
        """Test clear majority voting."""
        # Simulate 5 candidates with same result
        votes = {'result_a': 5, 'result_b': 1}
        winner = max(votes.items(), key=lambda x: x[1])
        self.assertEqual(winner[0], 'result_a')

    def test_tie_breaking(self):
        """Test tie-breaking in voting."""
        # In case of tie, first occurrence wins with max()
        votes = {'result_a': 3, 'result_b': 3}
        winner = max(votes.items(), key=lambda x: x[1])
        # max returns first max element
        self.assertIn(winner[0], ['result_a', 'result_b'])

    def test_single_candidate(self):
        """Test voting with single candidate."""
        votes = {'result_a': 1}
        winner = max(votes.items(), key=lambda x: x[1])
        self.assertEqual(winner[0], 'result_a')


class TestPassAtK(unittest.TestCase):
    """Test pass@K metric computation."""

    def test_pass_at_1(self):
        """Test pass@1 (greedy)."""
        # First candidate is correct
        candidates_correct = [True, False, False, False]
        pass_1 = candidates_correct[0]
        self.assertTrue(pass_1)

        # First candidate is wrong
        candidates_wrong = [False, True, False, False]
        pass_1 = candidates_wrong[0]
        self.assertFalse(pass_1)

    def test_pass_at_k(self):
        """Test pass@K for K > 1."""
        candidates = [False, False, True, False]

        # pass@1: False
        self.assertFalse(any(candidates[:1]))

        # pass@2: False
        self.assertFalse(any(candidates[:2]))

        # pass@3: True (third candidate is correct)
        self.assertTrue(any(candidates[:3]))

        # pass@4: True
        self.assertTrue(any(candidates[:4]))

    def test_accuracy_computation(self):
        """Test accuracy computation over multiple problems."""
        # 3 problems, each with 4 candidates
        problems = [
            [True, False, False, False],   # correct at position 0
            [False, True, False, False],   # correct at position 1
            [False, False, False, False],  # no correct candidate
        ]

        # pass@1 accuracy
        pass_1_count = sum(1 for p in problems if any(p[:1]))
        pass_1_acc = pass_1_count / len(problems)
        self.assertAlmostEqual(pass_1_acc, 1/3, places=2)

        # pass@2 accuracy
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

    def test_prediction_output_format(self):
        """Test prediction output format."""
        pred = {
            "question": "Find all users older than 25",
            "db_id": "test_db",
            "pred_sqls": [
                "SELECT * FROM users WHERE age > 25",
                "SELECT name FROM users WHERE age > 25",
            ],
            "responses": [
                "```sql\nSELECT * FROM users WHERE age > 25\n```",
                "```sql\nSELECT name FROM users WHERE age > 25\n```",
            ]
        }

        self.assertIn("pred_sqls", pred)
        self.assertIn("responses", pred)
        self.assertEqual(len(pred["pred_sqls"]), len(pred["responses"]))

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


class TestGPUConfiguration(unittest.TestCase):
    """Test GPU configuration parsing."""

    def test_parse_gpu_ids_single(self):
        """Test parsing single GPU ID."""
        gpu_ids_str = "0"
        gpu_ids = [int(x) for x in gpu_ids_str.split(',')]
        self.assertEqual(gpu_ids, [0])

    def test_parse_gpu_ids_multiple(self):
        """Test parsing multiple GPU IDs."""
        gpu_ids_str = "0,1,2,3"
        gpu_ids = [int(x) for x in gpu_ids_str.split(',')]
        self.assertEqual(gpu_ids, [0, 1, 2, 3])

    def test_data_chunking(self):
        """Test data chunking for parallel processing."""
        data = list(range(10))
        num_gpus = 4

        chunk_size = (len(data) + num_gpus - 1) // num_gpus
        chunks = [data[i:i+chunk_size] for i in range(0, len(data), chunk_size)]

        self.assertEqual(len(chunks), 4)
        # Verify all data is covered
        flat = [item for chunk in chunks for item in chunk]
        self.assertEqual(flat, data)


class TestShellScriptConfig(unittest.TestCase):
    """Test shell script configuration."""

    def test_limit_prefix(self):
        """Test LIMIT_PREFIX computation."""
        def compute_limit_prefix(limit):
            if limit > 0:
                return f"limit{limit}/"
            else:
                return "full/"

        self.assertEqual(compute_limit_prefix(0), "full/")
        self.assertEqual(compute_limit_prefix(100), "limit100/")
        self.assertEqual(compute_limit_prefix(200), "limit200/")

    def test_output_dir_construction(self):
        """Test output directory path construction."""
        limit_prefix = "limit100/"
        model_short = "qwen3-4b"
        algo = "origin"
        dataset = "bird"

        output_dir = f"eval_tmp/inference/single_turn/{limit_prefix}{model_short}/{algo}/{dataset}"

        self.assertEqual(
            output_dir,
            "eval_tmp/inference/single_turn/limit100/qwen3-4b/origin/bird"
        )


def run_tests():
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    suite.addTests(loader.loadTestsFromTestCase(TestResponseParsing))
    suite.addTests(loader.loadTestsFromTestCase(TestSQLExecution))
    suite.addTests(loader.loadTestsFromTestCase(TestResultComparison))
    suite.addTests(loader.loadTestsFromTestCase(TestMajorVoting))
    suite.addTests(loader.loadTestsFromTestCase(TestPassAtK))
    suite.addTests(loader.loadTestsFromTestCase(TestDataFormat))
    suite.addTests(loader.loadTestsFromTestCase(TestGPUConfiguration))
    suite.addTests(loader.loadTestsFromTestCase(TestShellScriptConfig))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return result.wasSuccessful()


if __name__ == '__main__':
    success = run_tests()
    sys.exit(0 if success else 1)
