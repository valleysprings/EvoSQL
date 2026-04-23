"""Training-side data loader for canonical two-stage SDPO."""

from __future__ import annotations

import json
import os
import random
import sqlite3
from typing import Any, Dict, List, Sequence, Tuple

from prompt.sdpo import (
    SDPO_STAGE1_OUTPUT_FORMAT,
    SDPO_STAGE1_ROUND0_PROMPT_TEMPLATE,
    SDPO_STAGE2_GT_EXEC_TEACHER_BLOCK_TEMPLATE,
    SDPO_STAGE2_GT_TEACHER_BLOCK_TEMPLATE,
    SDPO_STAGE2_OUTPUT_FORMAT,
    SDPO_STAGE2_ROUND0_PROMPT_TEMPLATE,
)


def normalize_sql(sql: str) -> str:
    return " ".join((sql or "").strip().split())


def truncate_text(text: str, limit: int = 800) -> str:
    text = str(text or "").strip()
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def extract_base_prompt(prompt_data: Any) -> str:
    if hasattr(prompt_data, "tolist"):
        prompt_data = prompt_data.tolist()
    if isinstance(prompt_data, list) and prompt_data:
        first = prompt_data[0]
        if isinstance(first, dict):
            return str(first.get("content", "")).strip()
        return str(first).strip()
    if isinstance(prompt_data, dict):
        return str(prompt_data.get("content", "")).strip()
    return str(prompt_data or "").strip()


def format_sql_execution_result(db_path: str, sql: str) -> str:
    sql = normalize_sql(sql)
    if not sql:
        return "No SQL provided."
    if not os.path.isfile(db_path):
        return f"Database file not found: {db_path}"

    conn = sqlite3.connect(db_path)
    try:
        cursor = conn.cursor()
        cursor.execute(sql)
        rows = cursor.fetchall()
        preview = truncate_text(json.dumps(rows[:3], ensure_ascii=False), limit=300)
        return f"Executable with {len(rows)} row(s). Preview: {preview}"
    except Exception as exc:
        return f"Execution error: {exc}"
    finally:
        conn.close()


def build_stage1_prompt(base_prompt: str) -> str:
    return SDPO_STAGE1_ROUND0_PROMPT_TEMPLATE.format(
        base_prompt=base_prompt.strip(),
        output_format=SDPO_STAGE1_OUTPUT_FORMAT,
    ).strip()


def build_stage2_prompt(base_prompt: str) -> str:
    return SDPO_STAGE2_ROUND0_PROMPT_TEMPLATE.format(
        base_prompt=base_prompt.strip(),
        output_format=SDPO_STAGE2_OUTPUT_FORMAT,
    ).strip()


def load_synsql_seed_examples(
    synsql_dir: str,
    split: str = "full",
    sample_size: int = 5000,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover - runtime environment dependent
        raise ImportError(
            "pandas with parquet support is required to load the SDPO seed dataset. "
            "Install pyarrow or fastparquet in the training environment."
        ) from exc

    data_file = os.path.join(synsql_dir, f"{split}.parquet")
    if not os.path.isfile(data_file):
        raise FileNotFoundError(f"SynSQL parquet file not found: {data_file}")

    df = pd.read_parquet(data_file)
    if sample_size > 0 and len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=seed)
    df = df.reset_index(drop=True)

    examples: List[Dict[str, Any]] = []
    for idx, row in df.iterrows():
        row_dict = row.to_dict()
        db_id = str(row_dict.get("db_id", "")).strip()
        question = str(row_dict.get("question", "")).strip()
        if not db_id or not question:
            continue

        reward_model = row_dict.get("reward_model", {}) or {}
        ground_truth = reward_model.get("ground_truth", {}) if isinstance(reward_model, dict) else {}
        gold_sql = normalize_sql(ground_truth.get("sql", row_dict.get("sql", "")))
        if not gold_sql:
            continue

        base_prompt = extract_base_prompt(row_dict.get("prompt"))
        db_path = os.path.join(synsql_dir, "databases", db_id, f"{db_id}.sqlite")
        gold_execution_result = format_sql_execution_result(db_path=db_path, sql=gold_sql)

        examples.append(
            {
                "uid": f"{db_id}::{idx}",
                "index": idx,
                "db_id": db_id,
                "question": question,
                "base_prompt": base_prompt,
                "gold_sql": gold_sql,
                "db_path": db_path,
                "gold_execution_result": gold_execution_result,
            }
        )

    return examples


def build_seed_record(example: Dict[str, Any]) -> Dict[str, Any]:
    stage2_gt_block = SDPO_STAGE2_GT_TEACHER_BLOCK_TEMPLATE.format(gold_sql=example["gold_sql"]).strip()
    stage2_gt_exec_block = SDPO_STAGE2_GT_EXEC_TEACHER_BLOCK_TEMPLATE.format(
        gold_execution_result=example["gold_execution_result"]
    ).strip()
    return {
        "data_source": "sdpo_seed_synsql",
        "uid": example["uid"],
        "__num_turns__": 1,
        "prompt_stage1": [{"role": "user", "content": build_stage1_prompt(example["base_prompt"])}],
        "prompt_stage2": [{"role": "user", "content": build_stage2_prompt(example["base_prompt"])}],
        "reward_model": {
            "style": "rule",
            "ground_truth": {
                "db_id": example["db_id"],
                "sql": example["gold_sql"],
                "question": example["question"],
            },
        },
        "extra_info": {
            "index": example["index"],
            "phase": "seed",
            "db_path": example["db_path"],
            "stage2_teacher_gt_block": stage2_gt_block,
            "stage2_teacher_gt_exec_block": stage2_gt_exec_block,
        },
    }


def load_sdpo_seed_records(
    synsql_dir: str,
    split: str = "full",
    sample_size: int = 5000,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    examples = load_synsql_seed_examples(
        synsql_dir=synsql_dir,
        split=split,
        sample_size=sample_size,
        seed=seed,
    )
    records = [build_seed_record(example) for example in examples]
    metadata = {
        "dataset_type": "sdpo_seed_synsql",
        "num_seed_examples": len(examples),
        "num_records": len(records),
        "synsql_split": split,
        "sample_size": sample_size,
    }
    return records, metadata


def split_records(records: List[Dict[str, Any]], val_ratio: float, seed: int) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rng = random.Random(seed)
    shuffled = list(records)
    rng.shuffle(shuffled)
    if not shuffled:
        return [], []
    val_size = int(len(shuffled) * val_ratio)
    if val_ratio > 0 and val_size == 0:
        val_size = 1
    if val_size >= len(shuffled):
        val_size = max(1, len(shuffled) - 1)
    val_records = shuffled[:val_size]
    train_records = shuffled[val_size:]
    return train_records, val_records


def write_jsonl(records: Sequence[Dict[str, Any]], output_path: str) -> None:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_parquet(records: Sequence[Dict[str, Any]], output_path: str) -> None:
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover - runtime environment dependent
        raise ImportError("pandas with parquet support is required to write parquet training files.") from exc

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    dataframe = pd.DataFrame(list(records))
    dataframe.to_parquet(output_path, index=False)


def write_sdpo_seed_artifacts(
    output_dir: str,
    train_records: Sequence[Dict[str, Any]],
    val_records: Sequence[Dict[str, Any]],
    metadata: Dict[str, Any],
) -> Dict[str, Any]:
    write_jsonl(train_records, os.path.join(output_dir, "train.jsonl"))
    write_jsonl(val_records, os.path.join(output_dir, "val.jsonl"))
    write_parquet(train_records, os.path.join(output_dir, "train.parquet"))
    write_parquet(val_records, os.path.join(output_dir, "val.parquet"))

    meta = {
        **metadata,
        "num_train": len(train_records),
        "num_val": len(val_records),
    }
    with open(os.path.join(output_dir, "meta.json"), "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2, ensure_ascii=False)
    return meta
