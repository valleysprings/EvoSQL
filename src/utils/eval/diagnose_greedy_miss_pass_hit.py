#!/usr/bin/env python3
"""Diagnose cases where pass@K succeeds but greedy fails."""

import argparse
import csv
import json
import re
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from utils.eval.grid_eval import _load_gold_data, _load_pred_data, load_or_execute_gold_results
from utils.eval.sql_execution import DEFAULT_TIMEOUT, compare_results


DATA_DIRS = {
    "bird": "data/BIRD",
    "spider-dev": "data/Spider",
    "spider-test": "data/Spider",
}


def infer_dataset(pred_file: Path) -> str:
    match = re.match(r"(.+)_T\d+_results\.json$", pred_file.name)
    if not match:
        raise ValueError(f"Cannot infer dataset from filename: {pred_file.name}")
    dataset = match.group(1)
    if dataset not in DATA_DIRS:
        raise ValueError(f"Unsupported dataset inferred from filename: {dataset}")
    return dataset


def normalize_result(value):
    if value is None or isinstance(value, frozenset):
        return value
    if isinstance(value, list):
        try:
            return frozenset(tuple(row) if isinstance(row, list) else row for row in value)
        except (TypeError, ValueError):
            return value
    return value


def is_correct(pred_info, gold_info) -> bool:
    if not pred_info or not gold_info:
        return False
    pred_valid = bool(pred_info.get("has_result", False) or pred_info.get("result") is not None)
    gold_valid = bool(gold_info.get("valid", False))
    if not pred_valid or not gold_valid:
        return False
    return compare_results(
        normalize_result(pred_info.get("result")),
        gold_info.get("query_result"),
        permute_columns=False,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-file", required=True, help="Path to *_T*_results.json")
    parser.add_argument("--output", default=None, help="Output CSV path")
    parser.add_argument("--k", type=int, default=None, help="Candidate cutoff. Default: max candidates in file")
    parser.add_argument("--data-dir", default=None, help="Override dataset data dir")
    parser.add_argument("--num-workers", type=int, default=32)
    args = parser.parse_args()

    pred_file = Path(args.pred_file)
    dataset = infer_dataset(pred_file)
    data_dir = args.data_dir or DATA_DIRS[dataset]
    output = Path(args.output) if args.output else pred_file.with_name(
        f"{pred_file.stem}_greedy_miss_pass_hit.csv"
    )

    with open(pred_file, encoding="utf-8") as f:
        pred_json = json.load(f)

    n_questions = len(pred_json)
    pred_sqls, _exec_infos, raw_exec_infos, questions = _load_pred_data(str(pred_file), limit=None)
    if raw_exec_infos is None:
        raise RuntimeError(f"{pred_file} does not contain cached exec_infos")

    k = args.k or max((len(sqls) for sqls in pred_sqls), default=0)
    db_files, gold_sqls, _gold_file, _db_path = _load_gold_data(
        dataset, data_dir, None, limit=n_questions
    )
    gold_results = load_or_execute_gold_results(
        dataset,
        db_files,
        gold_sqls,
        num_workers=args.num_workers,
        timeout=DEFAULT_TIMEOUT,
        logger=None,
    )

    rows = []
    greedy_correct = 0
    pass_correct = 0
    rank_hist = {}

    n = min(n_questions, len(pred_sqls), len(raw_exec_infos), len(gold_results))
    for q_idx in range(n):
        infos = raw_exec_infos[q_idx][:k]
        sqls = pred_sqls[q_idx][:k]
        correctness = [is_correct(info, gold_results[q_idx]) for info in infos]
        greedy_ok = bool(correctness and correctness[0])
        pass_ok = any(correctness)
        greedy_correct += int(greedy_ok)
        pass_correct += int(pass_ok)
        if greedy_ok or not pass_ok:
            continue

        first_idx = next(i for i, ok in enumerate(correctness) if ok)
        rank_hist[first_idx + 1] = rank_hist.get(first_idx + 1, 0) + 1
        item = pred_json[q_idx]
        rows.append({
            "problem_idx": q_idx,
            "db_id": item.get("db_id", ""),
            "question": item.get("question", questions[q_idx] if q_idx < len(questions) else ""),
            "first_correct_rank_1based": first_idx + 1,
            "first_correct_idx_0based": first_idx,
            "greedy_sql": sqls[0] if sqls else "",
            "first_correct_sql": sqls[first_idx] if first_idx < len(sqls) else "",
            "gt_sql": gold_sqls[q_idx] if q_idx < len(gold_sqls) else "",
            "greedy_result": infos[0].get("result") if infos else "",
            "first_correct_result": infos[first_idx].get("result") if first_idx < len(infos) else "",
        })

    output.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "problem_idx",
        "db_id",
        "question",
        "first_correct_rank_1based",
        "first_correct_idx_0based",
        "greedy_sql",
        "first_correct_sql",
        "gt_sql",
        "greedy_result",
        "first_correct_result",
    ]
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    denom = n or 1
    print(f"pred_file={pred_file}")
    print(f"K={k} n={n} greedy={greedy_correct}/{n}={greedy_correct/denom:.3f} "
          f"pass={pass_correct}/{n}={pass_correct/denom:.3f} miss_hit={len(rows)}")
    print(f"output={output}")
    print("rank_hist=" + json.dumps(dict(sorted(rank_hist.items())), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
