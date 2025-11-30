#!/usr/bin/env python3
"""
Phase 0: Error Collection Pipeline for Curriculum Learning

This script orchestrates the complete Phase 0 pipeline:
- Phase 0.1: Run inference on train.parquet to get predictions
- Phase 0.2: Compare predictions with gold SQL, mark errors
- Phase 0.3: Analyze error distribution
- Phase 0.4: Generate error_cases.jsonl

Usage:
    python finetuning/scripts/run_phase0.py \
        --model /path/to/model \
        --data data/train.parquet \
        --output-dir finetuning/data \
        --num-gpus 4

    # Or use existing predictions:
    python finetuning/scripts/run_phase0.py \
        --predictions finetuning/data/predictions.jsonl \
        --data data/train.parquet \
        --output-dir finetuning/data
"""

import os
import sys
import json
import re
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, asdict, field
from collections import defaultdict
from tqdm import tqdm
import pandas as pd

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

# Import SQL repair modules
SQL_REPAIR_PATH = PROJECT_ROOT / "src" / "sql-repair"
sys.path.insert(0, str(SQL_REPAIR_PATH))

try:
    from detector.sql_parser import SQLParser
    from detector.error_types import ClauseType, ErrorType
    from detector.clause_detector import ClauseErrorDetector
except ImportError as e:
    print(f"Warning: Could not import sql-repair modules: {e}")
    print(f"SQL repair path: {SQL_REPAIR_PATH}")
    # Fallback to simpler comparison
    SQLParser = None
    ClauseErrorDetector = None


@dataclass
class ErrorCase:
    """Single error case for curriculum learning."""
    idx: int
    db_id: str
    question: str
    question_style: str
    sql_complexity: str
    gold_sql: str
    pred_sql: str
    error_type: str
    error_detail: str
    clause_errors: List[Dict] = field(default_factory=list)
    prompt: str = ""
    schema: str = ""


class Phase0Pipeline:
    """Complete Phase 0 pipeline for error collection."""

    def __init__(
        self,
        data_path: str,
        output_dir: str,
        model_path: str = None,
        predictions_path: str = None,
        num_gpus: int = 4,
        gpu_ids: str = None,
        temperature: float = 0.8,
        n_samples: int = 1,
        sample_limit: int = None,
    ):
        self.data_path = Path(data_path)

        # Create subfolder based on model name
        base_output_dir = Path(output_dir)
        if model_path:
            # Extract model name from path (e.g., "models/qwen3-4b" -> "qwen3-4b")
            model_name = Path(model_path).name
            # Handle merged checkpoint paths like "xxx/global_step_15_merged"
            if "step" in model_name.lower() or "merged" in model_name.lower():
                # Use parent folder name instead
                model_name = Path(model_path).parent.name + "_" + model_name
            self.output_dir = base_output_dir / model_name
        else:
            self.output_dir = base_output_dir / "predictions"

        self.output_dir.mkdir(parents=True, exist_ok=True)
        print(f"Output directory: {self.output_dir}")

        self.model_path = model_path
        self.predictions_path = predictions_path
        self.num_gpus = num_gpus
        self.gpu_ids = gpu_ids
        self.temperature = temperature
        self.n_samples = n_samples
        self.sample_limit = sample_limit

        # Initialize clause detector for structural comparison
        if ClauseErrorDetector is not None:
            self.detector = ClauseErrorDetector()
            self.parser = SQLParser()
        else:
            self.detector = None
            self.parser = None
            print("Warning: Using fallback string comparison (sql-repair not available)")

        # Statistics
        self.stats = defaultdict(int)
        self.error_cases: List[ErrorCase] = []
        self.correct_cases: List[Dict] = []

    def run(self):
        """Run the complete Phase 0 pipeline."""
        print("=" * 60)
        print("Phase 0: Error Collection Pipeline")
        print("=" * 60)

        # Step 0.1: Get predictions
        df, predictions = self._get_predictions()

        # Step 0.2: Compare and mark errors
        self._compare_and_mark_errors(df, predictions)

        # Step 0.3: Analyze error distribution
        analysis = self._analyze_errors()

        # Step 0.4: Save results
        self._save_results(analysis)

        # Print summary
        self._print_summary(analysis)

        return analysis

    def _get_predictions(self) -> Tuple[pd.DataFrame, List[str]]:
        """Get predictions either by running inference or loading from file."""
        # Load data
        print(f"\n[Phase 0.1] Loading data from {self.data_path}...")
        df = self._load_data()

        if self.sample_limit:
            df = df.head(self.sample_limit)
            print(f"Limited to {self.sample_limit} samples")

        # Get predictions
        if self.predictions_path:
            print(f"Loading existing predictions from {self.predictions_path}...")
            predictions = self._load_predictions()
        elif self.model_path:
            print(f"Running inference with model: {self.model_path}...")
            predictions = self._run_inference(df)
        else:
            raise ValueError("Either --predictions or --model must be specified")

        # Ensure predictions match data length
        if len(predictions) > len(df):
            predictions = predictions[:len(df)]
        elif len(predictions) < len(df):
            print(f"Warning: Only {len(predictions)} predictions for {len(df)} samples")
            df = df.head(len(predictions))

        print(f"Got {len(predictions)} predictions for {len(df)} samples")
        return df, predictions

    def _load_data(self) -> pd.DataFrame:
        """Load training data from parquet/json/jsonl."""
        if self.data_path.suffix == '.parquet':
            return pd.read_parquet(self.data_path)
        elif self.data_path.suffix == '.json':
            return pd.read_json(self.data_path)
        elif self.data_path.suffix == '.jsonl':
            return pd.read_json(self.data_path, lines=True)
        else:
            raise ValueError(f"Unsupported format: {self.data_path.suffix}")

    def _load_predictions(self) -> List[str]:
        """Load predictions from file."""
        predictions = []
        pred_path = Path(self.predictions_path)

        if pred_path.suffix == '.jsonl':
            with open(pred_path) as f:
                for line in f:
                    item = json.loads(line)
                    # Try various field names
                    pred = (item.get('pred_sql') or item.get('pred_sqls', [None])[0]
                            or item.get('sql') or item.get('generated_sql', ''))
                    predictions.append(pred if pred else '')
        elif pred_path.suffix == '.json':
            with open(pred_path) as f:
                data = json.load(f)
                if isinstance(data, list):
                    for item in data:
                        pred = (item.get('pred_sql') or item.get('pred_sqls', [None])[0]
                                or item.get('sql') or item.get('generated_sql', ''))
                        predictions.append(pred if pred else '')

        return predictions

    def _run_inference(self, df: pd.DataFrame) -> List[str]:
        """Run inference using vLLM."""
        # Prepare input data
        input_data = []
        for idx, row in df.iterrows():
            item = {
                'idx': idx,
                'db_id': row['db_id'],
                'question': row['question'],
                'prompt': row.get('prompt', ''),
            }
            input_data.append(item)

        # Save input for inference script
        input_file = self.output_dir / "inference_input.json"
        with open(input_file, 'w') as f:
            serializable_data = [self._convert_to_serializable(item) for item in input_data]
            json.dump(serializable_data, f, indent=2, ensure_ascii=False)

        # Run inference using simple script (doesn't need cache files)
        output_file = self.output_dir / "predictions.json"

        # Build command
        gpu_arg = f"--gpu-ids {self.gpu_ids}" if self.gpu_ids else ""
        cmd = f"""python {PROJECT_ROOT}/finetuning/scripts/inference_simple.py \
            --model {self.model_path} \
            --input {input_file} \
            --output {output_file} \
            --num-gpus {self.num_gpus} \
            {gpu_arg} \
            --n-samples {self.n_samples} \
            --temperature {self.temperature}"""

        print(f"Running: {cmd}")
        ret = os.system(cmd)
        if ret != 0:
            print(f"Warning: Inference command returned {ret}")

        # Load predictions
        if output_file.exists():
            self.predictions_path = str(output_file)
            return self._load_predictions()
        else:
            raise RuntimeError("Inference failed - no output file generated")

    def _compare_and_mark_errors(self, df: pd.DataFrame, predictions: List[str]):
        """Compare predictions with gold SQL and mark errors (Phase 0.2)."""
        print(f"\n[Phase 0.2] Comparing predictions with gold SQL...")

        for idx, (_, row) in enumerate(tqdm(df.iterrows(), total=len(df), desc="Comparing")):
            pred_sql = predictions[idx] if idx < len(predictions) else ""
            gold_sql = row['sql']
            question = row['question']
            db_id = row['db_id']

            # Clean SQL
            pred_sql = self._clean_sql(pred_sql)
            gold_sql = self._clean_sql(gold_sql)

            # Structural comparison using clause detector
            if self.detector is not None:
                detection_result = self.detector.detect_with_gold(
                    pred_sql=pred_sql,
                    gold_sql=gold_sql,
                    question=question,
                )
                is_correct = detection_result.is_correct and pred_sql.strip() != ""
            else:
                # Fallback: simple string comparison
                detection_result = None
                is_correct = self._normalize_sql(pred_sql) == self._normalize_sql(gold_sql)

            # Also check for exact match (normalized)
            if not is_correct and self._normalize_sql(pred_sql) == self._normalize_sql(gold_sql):
                is_correct = True

            if is_correct:
                self.stats['correct'] += 1
                self.correct_cases.append({
                    'idx': idx,
                    'db_id': db_id,
                    'question': question,
                    'gold_sql': gold_sql,
                    'pred_sql': pred_sql,
                })
            else:
                # Categorize error type
                if not pred_sql.strip():
                    error_type = "empty_prediction"
                    error_detail = "Model produced empty SQL"
                    clause_errors = []
                elif detection_result is not None and not detection_result.is_correct:
                    # Get primary error type from clause errors
                    if detection_result.clause_errors:
                        primary_error = detection_result.clause_errors[0]
                        error_type = f"{primary_error.clause.value}_{primary_error.error_type.value}"
                        error_detail = primary_error.description
                        clause_errors = [
                            {
                                'clause': e.clause.value,
                                'error_type': e.error_type.value,
                                'description': e.description,
                                'original': e.original,
                                'suggested': e.suggested,
                            }
                            for e in detection_result.clause_errors
                        ]
                    else:
                        error_type = "semantic_mismatch"
                        error_detail = "SQL structure differs from gold"
                        clause_errors = []
                elif detection_result is None:
                    # Fallback comparison
                    error_type = "string_mismatch"
                    error_detail = "SQL does not match gold (string comparison)"
                    clause_errors = []
                else:
                    error_type = "unknown"
                    error_detail = "Unknown error"
                    clause_errors = []

                self.stats[error_type] += 1

                # Extract schema from prompt if available
                schema = self._extract_schema(row.get('prompt', ''))

                error_case = ErrorCase(
                    idx=idx,
                    db_id=db_id,
                    question=question,
                    question_style=row.get('question_style', ''),
                    sql_complexity=row.get('sql_complexity', ''),
                    gold_sql=gold_sql,
                    pred_sql=pred_sql,
                    error_type=error_type,
                    error_detail=error_detail,
                    clause_errors=clause_errors,
                    prompt=row.get('prompt', ''),
                    schema=schema,
                )
                self.error_cases.append(error_case)

    def _clean_sql(self, sql: str) -> str:
        """Clean SQL string."""
        if not sql:
            return ""
        # Remove markdown code blocks
        sql = re.sub(r'```sql\s*', '', sql)
        sql = re.sub(r'```\s*', '', sql)
        # Remove extra whitespace
        sql = re.sub(r'\s+', ' ', sql.strip())
        return sql

    def _normalize_sql(self, sql: str) -> str:
        """Normalize SQL for comparison."""
        sql = self._clean_sql(sql).upper()
        sql = re.sub(r'\s*,\s*', ', ', sql)
        sql = re.sub(r'\s*=\s*', ' = ', sql)
        sql = re.sub(r'\s+', ' ', sql)
        return sql.strip()

    def _extract_schema(self, prompt) -> str:
        """Extract database schema from prompt."""
        if not prompt:
            return ""
        # Handle bytes or string
        if isinstance(prompt, bytes):
            prompt = prompt.decode('utf-8', errors='ignore')
        elif isinstance(prompt, list):
            # Chat format - extract content
            contents = []
            for msg in prompt:
                if isinstance(msg, dict):
                    content = msg.get('content', '')
                    if isinstance(content, bytes):
                        content = content.decode('utf-8', errors='ignore')
                    contents.append(str(content))
            prompt = '\n'.join(contents)
        prompt = str(prompt)
        # Look for schema between "Database Schema:" and next section
        match = re.search(r'Database Schema:\s*(.*?)(?=\n\n|\nExternal Knowledge|\nSQL Complexity|$)',
                         prompt, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()
        return ""

    def _analyze_errors(self) -> Dict:
        """Analyze error distribution (Phase 0.3)."""
        print(f"\n[Phase 0.3] Analyzing error distribution...")

        total = self.stats['correct'] + len(self.error_cases)
        accuracy = self.stats['correct'] / total if total > 0 else 0

        analysis = {
            'total_samples': total,
            'correct_count': self.stats['correct'],
            'error_count': len(self.error_cases),
            'accuracy': accuracy,
            'error_type_distribution': {},
        }

        # Error type distribution
        error_type_counts = defaultdict(int)
        for case in self.error_cases:
            error_type_counts[case.error_type] += 1
        analysis['error_type_distribution'] = dict(error_type_counts)

        # Clause error distribution
        clause_counts = defaultdict(int)
        for case in self.error_cases:
            for ce in case.clause_errors:
                clause_counts[ce['clause']] += 1
        analysis['clause_error_distribution'] = dict(clause_counts)

        # By question style
        style_errors = defaultdict(int)
        style_total = defaultdict(int)
        for case in self.error_cases:
            style_errors[case.question_style] += 1
        for case in self.correct_cases:
            style_total[case.get('question_style', '')] += 1
        for case in self.error_cases:
            style_total[case.question_style] += 1

        analysis['by_question_style'] = {
            style: {
                'errors': style_errors[style],
                'total': style_total[style],
                'error_rate': style_errors[style] / style_total[style] if style_total[style] > 0 else 0
            }
            for style in style_total.keys()
        }

        # By db_id (top 10 most error-prone)
        db_errors = defaultdict(int)
        for case in self.error_cases:
            db_errors[case.db_id] += 1
        analysis['top_error_databases'] = dict(sorted(db_errors.items(), key=lambda x: -x[1])[:10])

        return analysis

    def _convert_to_serializable(self, obj):
        """Convert numpy arrays and other non-serializable types."""
        import numpy as np
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.integer, np.floating)):
            return obj.item()
        elif isinstance(obj, dict):
            return {k: self._convert_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._convert_to_serializable(v) for v in obj]
        elif isinstance(obj, bytes):
            return obj.decode('utf-8', errors='ignore')
        return obj

    def _save_results(self, analysis: Dict):
        """Save error cases and analysis (Phase 0.4)."""
        print(f"\n[Phase 0.4] Saving results to {self.output_dir}...")

        # Save error cases
        error_file = self.output_dir / "error_cases.jsonl"
        with open(error_file, 'w') as f:
            for case in self.error_cases:
                case_dict = self._convert_to_serializable(asdict(case))
                f.write(json.dumps(case_dict, ensure_ascii=False) + '\n')
        print(f"  Saved {len(self.error_cases)} error cases to {error_file}")

        # Save correct cases
        correct_file = self.output_dir / "correct_cases.jsonl"
        with open(correct_file, 'w') as f:
            for case in self.correct_cases:
                case_dict = self._convert_to_serializable(case)
                f.write(json.dumps(case_dict, ensure_ascii=False) + '\n')
        print(f"  Saved {len(self.correct_cases)} correct cases to {correct_file}")

        # Save analysis
        analysis_file = self.output_dir / "error_analysis.json"
        with open(analysis_file, 'w') as f:
            json.dump(analysis, f, indent=2, ensure_ascii=False)
        print(f"  Saved analysis to {analysis_file}")

    def _print_summary(self, analysis: Dict):
        """Print summary of collected errors."""
        print("\n" + "=" * 60)
        print("PHASE 0 SUMMARY")
        print("=" * 60)
        print(f"Total samples:  {analysis['total_samples']}")
        print(f"Correct:        {analysis['correct_count']} ({analysis['accuracy']:.2%})")
        print(f"Errors:         {analysis['error_count']} ({1-analysis['accuracy']:.2%})")

        print("\nError Type Distribution:")
        for error_type, count in sorted(analysis['error_type_distribution'].items(), key=lambda x: -x[1]):
            pct = count / analysis['error_count'] * 100 if analysis['error_count'] > 0 else 0
            print(f"  {error_type}: {count} ({pct:.1f}%)")

        if analysis.get('clause_error_distribution'):
            print("\nClause Error Distribution:")
            for clause, count in sorted(analysis['clause_error_distribution'].items(), key=lambda x: -x[1]):
                print(f"  {clause}: {count}")

        print("\nTop Error-Prone Question Styles:")
        by_style = analysis['by_question_style']
        for style, data in sorted(by_style.items(), key=lambda x: -x[1]['error_rate'])[:5]:
            if data['total'] > 0:
                print(f"  {style[:40]}...: {data['errors']}/{data['total']} ({data['error_rate']:.1%})")

        print("\nTop Error-Prone Databases:")
        for db_id, count in list(analysis['top_error_databases'].items())[:5]:
            print(f"  {db_id[:40]}...: {count} errors")

        print("\n" + "=" * 60)
        print("Phase 0 Complete!")
        print(f"Next step: Run Phase 1 to build detector training data")
        print(f"  python finetuning/scripts/build_detector_data.py \\")
        print(f"      --error-cases {self.output_dir}/error_cases.jsonl \\")
        print(f"      --correct-cases {self.output_dir}/correct_cases.jsonl \\")
        print(f"      --output {self.output_dir}/detector_train.jsonl")
        print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Phase 0: Error Collection Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Run inference and collect errors:
    python finetuning/scripts/run_phase0.py \\
        --model checkpoints/8GPU-Qwen2.5-Coder-3B-Instruct-GRPO-BASE/global_step_15_merged \\
        --data data/train.parquet \\
        --output-dir finetuning/data \\
        --num-gpus 4

    # Use existing predictions:
    python finetuning/scripts/run_phase0.py \\
        --predictions finetuning/data/predictions.json \\
        --data data/train.parquet \\
        --output-dir finetuning/data
        """
    )

    parser.add_argument("--data", type=str, default="data/train.parquet",
                        help="Path to training data (parquet/json/jsonl)")
    parser.add_argument("--model", type=str, default=None,
                        help="Model path for inference")
    parser.add_argument("--predictions", type=str, default=None,
                        help="Path to existing predictions file")
    parser.add_argument("--output-dir", type=str, default="finetuning/data",
                        help="Output directory for results")
    parser.add_argument("--num-gpus", type=int, default=4,
                        help="Number of GPUs for data parallel inference")
    parser.add_argument("--gpu-ids", type=str, default=None,
                        help="Comma-separated GPU IDs (e.g., '0,1,2,3')")
    parser.add_argument("--temperature", type=float, default=0.8,
                        help="Sampling temperature")
    parser.add_argument("--n-samples", type=int, default=1,
                        help="Number of samples per query")
    parser.add_argument("--sample-limit", type=int, default=None,
                        help="Limit number of samples (for testing)")

    args = parser.parse_args()

    if not args.model and not args.predictions:
        parser.error("Either --model or --predictions must be specified")

    pipeline = Phase0Pipeline(
        data_path=args.data,
        output_dir=args.output_dir,
        model_path=args.model,
        predictions_path=args.predictions,
        num_gpus=args.num_gpus,
        gpu_ids=args.gpu_ids,
        temperature=args.temperature,
        n_samples=args.n_samples,
        sample_limit=args.sample_limit,
    )

    pipeline.run()


if __name__ == "__main__":
    main()
