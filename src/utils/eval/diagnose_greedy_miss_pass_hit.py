#!/usr/bin/env python3
"""Diagnose cases where pass@K succeeds but greedy fails.

The output JSON is meant for debug runs: each miss-hit problem contains all
candidates, execution results, strict correctness, critic scores, and issues.
"""

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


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
    """Infer dataset from result filename or parent directories."""
    match = re.match(r"(.+)_T\d+_results\.json$", pred_file.name)
    if match and match.group(1) in DATA_DIRS:
        return match.group(1)

    match = re.match(r"(.+)_results\.json$", pred_file.name)
    if match and match.group(1) in DATA_DIRS:
        return match.group(1)

    for part in reversed(pred_file.parts):
        if part in DATA_DIRS:
            return part

    raise ValueError(f"Cannot infer dataset from path: {pred_file}")


def normalize_result(value: Any):
    if value is None or isinstance(value, frozenset):
        return value
    if isinstance(value, list):
        try:
            return frozenset(tuple(row) if isinstance(row, list) else row for row in value)
        except (TypeError, ValueError):
            return value
    return value


def is_correct(pred_info: Dict[str, Any], gold_info: Dict[str, Any], *, permute_columns: bool) -> bool:
    if not pred_info or not gold_info:
        return False
    pred_valid = bool(pred_info.get("has_result", False) or pred_info.get("result") is not None)
    gold_valid = bool(gold_info.get("valid", False))
    if not pred_valid or not gold_valid:
        return False
    return compare_results(
        normalize_result(pred_info.get("result")),
        gold_info.get("query_result"),
        permute_columns=permute_columns,
    )


def safe_json(value: Any) -> Any:
    try:
        json.dumps(value, ensure_ascii=False)
        return value
    except TypeError:
        return str(value)


def load_candidate_details(candidate_file: Optional[Path]) -> Dict[Tuple[int, int], Dict[str, Any]]:
    """Load candidate jsonl keyed by (problem_idx, cand_idx)."""
    details: Dict[Tuple[int, int], Dict[str, Any]] = {}
    if not candidate_file:
        return details
    if not candidate_file.exists():
        raise FileNotFoundError(f"candidate file not found: {candidate_file}")

    with candidate_file.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"bad JSON in {candidate_file}:{line_no}: {exc}") from exc
            if "problem_idx" not in item or "cand_idx" not in item:
                continue
            details[(int(item["problem_idx"]), int(item["cand_idx"]))] = item
    return details


def compact_exec_info(info: Dict[str, Any]) -> Dict[str, Any]:
    if not info:
        return {}
    return {
        "syntax_valid": info.get("syntax_valid"),
        "has_result": info.get("has_result"),
        "num_rows": info.get("num_rows", info.get("row_count")),
        "result_hash": safe_json(info.get("result_hash")),
        "result": safe_json(info.get("result")),
        "error_msg": info.get("error_msg") or info.get("error_message"),
        "timeout": info.get("timeout"),
    }


def build_candidate_record(
    q_idx: int,
    cand_idx: int,
    sql: str,
    exec_info: Dict[str, Any],
    correct: bool,
    candidate_details: Dict[Tuple[int, int], Dict[str, Any]],
    include_raw_response: bool,
    include_verifier_raw: bool,
) -> Dict[str, Any]:
    detail = candidate_details.get((q_idx, cand_idx), {})
    record = {
        "cand_idx": cand_idx,
        "rank_1based": cand_idx + 1,
        "correct": bool(correct),
        "sql": sql,
        "exec_info": compact_exec_info(exec_info),
        "critic": {
            "confidence": detail.get("confidence", detail.get("raw_score")),
            "raw_score": detail.get("raw_score"),
            "utility": detail.get("utility"),
            "selection_count": detail.get("selection_count"),
            "consistency_bonus": detail.get("consistency_bonus"),
            "verifier_scores": detail.get("verifier_scores"),
            "issues": detail.get("issues"),
            "discrepancy_summary": detail.get("discrepancy_summary"),
            "root_causes": detail.get("root_causes"),
            "requirement_checklist": detail.get("requirement_checklist"),
            "targets": detail.get("targets"),
            "next_target": detail.get("next_target"),
        },
        "source": detail.get("source"),
        "llm_metadata": detail.get("llm_metadata"),
    }
    if include_raw_response:
        record["raw_response"] = detail.get("raw_response")
    if include_verifier_raw:
        record["critic"]["verifier_raw_response"] = detail.get("verifier_raw_response")
    return record


def analyze_case(candidates: List[Dict[str, Any]], first_correct_idx: int) -> Dict[str, Any]:
    greedy = candidates[0] if candidates else {}
    first_correct = candidates[first_correct_idx] if first_correct_idx < len(candidates) else {}
    greedy_conf = (greedy.get("critic") or {}).get("confidence")
    correct_conf = (first_correct.get("critic") or {}).get("confidence")
    greedy_scores = (greedy.get("critic") or {}).get("verifier_scores") or {}
    correct_scores = (first_correct.get("critic") or {}).get("verifier_scores") or {}

    all_scores = [
        json.dumps((c.get("critic") or {}).get("verifier_scores"), sort_keys=True)
        for c in candidates
    ]
    unique_score_patterns = len(set(all_scores))

    likely_causes = []
    if greedy_conf is not None and correct_conf is not None and float(greedy_conf) >= float(correct_conf):
        likely_causes.append("critic_ranked_wrong_candidate_not_lower_than_first_correct")
    if unique_score_patterns == 1 and len(candidates) > 1:
        likely_causes.append("critic_scores_collapsed_identical_across_candidates")
    if greedy.get("exec_info", {}).get("result") != first_correct.get("exec_info", {}).get("result"):
        likely_causes.append("execution_result_differs_but_critic_did_not_select_correct")
    if greedy_scores == correct_scores and greedy_scores:
        likely_causes.append("same_verifier_scores_for_wrong_and_correct")
    if not likely_causes:
        likely_causes.append("candidate_order_or_tiebreak_selected_wrong_first")

    return {
        "greedy_confidence": greedy_conf,
        "first_correct_confidence": correct_conf,
        "greedy_scores": greedy_scores,
        "first_correct_scores": correct_scores,
        "unique_score_patterns": unique_score_patterns,
        "likely_causes": likely_causes,
    }


def write_csv_summary(path: Path, cases: List[Dict[str, Any]]) -> None:
    fields = [
        "problem_idx",
        "db_id",
        "question",
        "first_correct_rank_1based",
        "greedy_confidence",
        "first_correct_confidence",
        "likely_causes",
        "greedy_sql",
        "first_correct_sql",
        "gold_sql",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for case in cases:
            diagnosis = case["diagnosis"]
            candidates = case["candidates"]
            first_idx = case["first_correct_idx_0based"]
            writer.writerow({
                "problem_idx": case["problem_idx"],
                "db_id": case["db_id"],
                "question": case["question"],
                "first_correct_rank_1based": case["first_correct_rank_1based"],
                "greedy_confidence": diagnosis.get("greedy_confidence"),
                "first_correct_confidence": diagnosis.get("first_correct_confidence"),
                "likely_causes": ";".join(diagnosis.get("likely_causes", [])),
                "greedy_sql": candidates[0]["sql"] if candidates else "",
                "first_correct_sql": candidates[first_idx]["sql"] if first_idx < len(candidates) else "",
                "gold_sql": case["gold_sql"],
            })


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-file", required=True, help="Path to results JSON, e.g. bird_results.json")
    parser.add_argument("--candidate-file", default=None, help="Candidate JSONL with critic scores/issues")
    parser.add_argument("--output-json", default=None, help="Detailed output JSON path")
    parser.add_argument("--output-csv", default=None, help="Optional compact CSV summary path")
    parser.add_argument("--k", type=int, default=None, help="Candidate cutoff. Default: max candidates in file")
    parser.add_argument("--data-dir", default=None, help="Override dataset data dir")
    parser.add_argument("--num-workers", type=int, default=32)
    parser.add_argument("--permute-columns", action="store_true", help="Use column permutation tolerant correctness")
    parser.add_argument("--include-raw-response", action="store_true")
    parser.add_argument("--include-verifier-raw", action="store_true")
    args = parser.parse_args()

    pred_file = Path(args.pred_file)
    dataset = infer_dataset(pred_file)
    data_dir = args.data_dir or DATA_DIRS[dataset]
    output_json = Path(args.output_json) if args.output_json else pred_file.with_name(
        f"{pred_file.stem}_greedy_miss_pass_hit.json"
    )
    output_csv = Path(args.output_csv) if args.output_csv else None
    candidate_file = Path(args.candidate_file) if args.candidate_file else None

    with pred_file.open(encoding="utf-8") as f:
        pred_json = json.load(f)

    n_questions = len(pred_json)
    pred_sqls, _exec_infos, raw_exec_infos, questions = _load_pred_data(str(pred_file), limit=None)
    if raw_exec_infos is None:
        raise RuntimeError(f"{pred_file} does not contain cached exec_infos")

    candidate_details = load_candidate_details(candidate_file)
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

    cases = []
    greedy_correct = 0
    pass_correct = 0
    rank_hist: Dict[int, int] = {}

    n = min(n_questions, len(pred_sqls), len(raw_exec_infos), len(gold_results))
    for q_idx in range(n):
        infos = raw_exec_infos[q_idx][:k]
        sqls = pred_sqls[q_idx][:k]
        correctness = [
            is_correct(info, gold_results[q_idx], permute_columns=args.permute_columns)
            for info in infos
        ]
        greedy_ok = bool(correctness and correctness[0])
        pass_ok = any(correctness)
        greedy_correct += int(greedy_ok)
        pass_correct += int(pass_ok)
        if greedy_ok or not pass_ok:
            continue

        first_idx = next(i for i, ok in enumerate(correctness) if ok)
        rank_hist[first_idx + 1] = rank_hist.get(first_idx + 1, 0) + 1
        item = pred_json[q_idx]
        candidates = [
            build_candidate_record(
                q_idx=q_idx,
                cand_idx=cand_idx,
                sql=sqls[cand_idx] if cand_idx < len(sqls) else "",
                exec_info=infos[cand_idx] if cand_idx < len(infos) else {},
                correct=correctness[cand_idx] if cand_idx < len(correctness) else False,
                candidate_details=candidate_details,
                include_raw_response=args.include_raw_response,
                include_verifier_raw=args.include_verifier_raw,
            )
            for cand_idx in range(max(len(sqls), len(infos)))
        ]
        cases.append({
            "problem_idx": q_idx,
            "db_id": item.get("db_id", ""),
            "question": item.get("question", questions[q_idx] if q_idx < len(questions) else ""),
            "gold_sql": gold_sqls[q_idx] if q_idx < len(gold_sqls) else item.get("gold_sql", ""),
            "gold_result": safe_json(gold_results[q_idx].get("query_result")),
            "first_correct_idx_0based": first_idx,
            "first_correct_rank_1based": first_idx + 1,
            "greedy_idx_0based": 0,
            "candidates": candidates,
            "diagnosis": analyze_case(candidates, first_idx),
        })

    denom = n or 1
    summary = {
        "pred_file": str(pred_file),
        "candidate_file": str(candidate_file) if candidate_file else None,
        "dataset": dataset,
        "mode": "permute" if args.permute_columns else "strict",
        "k": k,
        "num_questions": n,
        "greedy_correct": greedy_correct,
        "pass_correct": pass_correct,
        "greedy_accuracy": greedy_correct / denom,
        "pass_accuracy": pass_correct / denom,
        "pass_minus_greedy": pass_correct - greedy_correct,
        "miss_hit_count": len(cases),
        "miss_hit_rate": len(cases) / denom,
        "first_correct_rank_histogram": dict(sorted(rank_hist.items())),
    }
    payload = {"summary": summary, "cases": cases}

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    if output_csv:
        write_csv_summary(output_csv, cases)

    print(f"pred_file={pred_file}")
    print(
        f"K={k} n={n} greedy={greedy_correct}/{n}={summary['greedy_accuracy']:.3f} "
        f"pass={pass_correct}/{n}={summary['pass_accuracy']:.3f} miss_hit={len(cases)}"
    )
    print(f"output_json={output_json}")
    if output_csv:
        print(f"output_csv={output_csv}")
    print("rank_hist=" + json.dumps(summary["first_correct_rank_histogram"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
