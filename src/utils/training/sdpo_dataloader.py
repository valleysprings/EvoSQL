"""Training-side data loader for canonical two-stage SDPO."""

from __future__ import annotations

import json
import os
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

from prompt.sdpo import (
    DEDUCTION_PROMPT_TEMPLATE,
    DEDUCTION_TEACHER_BLOCK_TEMPLATE,
    INDUCTION_PROMPT_TEMPLATE,
    INDUCTION_TEACHER_BLOCK_TEMPLATE,
)
from prompt.generator import build_elicit_prompt as build_elicit_user_prompt
from prompt.system import SQL_EXPERT_SYSTEM_ELICIT, SDPO_STUDENT_SYSTEM_PROMPT
from utils.preprocess.schema_cache import ensure_cache
from utils.preprocess.schema_linking import get_input_seq
from utils.training.sql_execution_feedback import format_sql_execution_results_batch, normalize_sql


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


def split_base_prompt(prompt_text: str, fallback_question: str = "", fallback_hint: str = "") -> Tuple[str, str, str]:
    prompt_text = str(prompt_text or "").strip()
    question_marker = "\n\nQuestion:"
    hint_marker = "\nHint:"
    if prompt_text.startswith("Schema:\n") and question_marker in prompt_text:
        schema_part, rest = prompt_text.split(question_marker, 1)
        schema = schema_part.removeprefix("Schema:\n").strip()
        if hint_marker in rest:
            question, hint = rest.split(hint_marker, 1)
        else:
            question, hint = rest, fallback_hint
        return schema.strip(), str(question).strip(), str(hint).strip()
    return prompt_text, str(fallback_question).strip(), str(fallback_hint).strip()


def extract_synsql_schema(prompt_data: Any) -> str:
    """Extract only the DDL schema from legacy SynSQL SQL-R1 chat prompts."""
    prompt_text = extract_base_prompt(prompt_data)
    marker = "Database Schema:"
    if marker not in prompt_text:
        return prompt_text.strip()

    schema = prompt_text.split(marker, 1)[1]
    stop_markers = [
        "\n\nExternal Knowledge:",
        "\n\nSQL Complexity Level:",
        "\n\nFor example:",
        "\n<|im_end|>",
        "<|im_end|>",
    ]
    stop_positions = [schema.find(marker) for marker in stop_markers if schema.find(marker) >= 0]
    if stop_positions:
        schema = schema[: min(stop_positions)]
    return schema.strip()


def build_deduction_prompt(schema: str, question: str, hint: str, gold_sql: str) -> str:
    return DEDUCTION_PROMPT_TEMPLATE.format(
        schema=str(schema).strip(),
        question=str(question).strip(),
        hint=str(hint).strip(),
        sql=normalize_sql(gold_sql),
    ).strip()


def build_induction_prompt(schema: str, question: str, hint: str, gold_execution_result: str) -> str:
    return INDUCTION_PROMPT_TEMPLATE.format(
        schema=str(schema).strip(),
        question=str(question).strip(),
        hint=str(hint).strip(),
        execution_result=str(gold_execution_result).strip(),
    ).strip()


def build_sdpo_messages(user_prompt: str) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": SDPO_STUDENT_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def build_elicit_messages(schema: str, question: str, hint: str) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": SQL_EXPERT_SYSTEM_ELICIT},
        {
            "role": "user",
            "content": build_elicit_user_prompt(
                schema=str(schema).strip(),
                question=str(question).strip(),
                hint=str(hint).strip(),
            ),
        },
    ]


def _resolve_first_existing(paths: Sequence[str]) -> Optional[str]:
    for path in paths:
        if path and os.path.exists(path):
            return path
    return None


def _sample_examples(records: List[Dict[str, Any]], sample_size: int, seed: int) -> List[Dict[str, Any]]:
    if sample_size > 0 and len(records) > sample_size:
        rng = random.Random(seed)
        records = rng.sample(records, sample_size)
    return records


def _build_example(
    *,
    uid: str,
    index: int,
    data_source: str,
    db_id: str,
    schema: str,
    question: str,
    hint: str,
    gold_sql: str,
    db_path: str,
    gold_execution_result: str = "",
) -> Dict[str, Any]:
    return {
        "uid": uid,
        "index": index,
        "data_source": data_source,
        "db_id": db_id,
        "schema": schema,
        "question": question,
        "hint": hint,
        "gold_sql": gold_sql,
        "db_path": db_path,
        "gold_execution_result": gold_execution_result,
    }


def _wrap_teacher_block(header: str, body: str) -> str:
    body = str(body or "").strip()
    if not body:
        return ""
    return f"{header}\n{body}".strip()


def _strip_teacher_execution_block(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    if text.startswith("## "):
        parts = text.split("\n", 1)
        if len(parts) == 2:
            return parts[1].strip()
    return text


def _extract_existing_gold_execution_result(raw_example: Dict[str, Any]) -> str:
    text = _strip_teacher_execution_block(raw_example.get("gold_execution_result", ""))
    if not text:
        return ""
    try:
        parsed = json.loads(text)
    except Exception:
        return text
    from utils.training.sql_execution_feedback import format_exec_result

    return format_exec_result(parsed)


def _attach_gold_execution_results(examples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    missing_indices = [
        idx
        for idx, example in enumerate(examples)
        if not str(example.get("gold_execution_result", "")).strip()
    ]
    if not missing_indices:
        return examples

    db_paths = [examples[idx]["db_path"] for idx in missing_indices]
    sqls = [examples[idx]["gold_sql"] for idx in missing_indices]
    execution_results = format_sql_execution_results_batch(db_paths, sqls)
    for idx, execution_result in zip(missing_indices, execution_results, strict=True):
        examples[idx]["gold_execution_result"] = execution_result
    return examples


def _build_prompted_examples(
    *,
    raw_examples: Sequence[Dict[str, Any]],
    data_source: str,
    dataset_name: str,
    database_dir: str,
    table_value_cache_path: str,
    table_info_cache_path: str,
) -> List[Dict[str, Any]]:
    ensure_cache(database_dir, table_value_cache_path)

    examples: List[Dict[str, Any]] = []
    for idx, raw_example in enumerate(raw_examples):
        db_id = str(raw_example.get("db_id", "")).strip()
        question = str(raw_example.get("question", "")).strip()
        if not db_id or not question:
            continue

        gold_sql = normalize_sql(raw_example.get("SQL", raw_example.get("query", "")))
        if not gold_sql:
            continue

        input_seq_dict = get_input_seq(
            data=dict(raw_example),
            database_path=database_dir,
            dataset_name=dataset_name,
            table_value_cache_path=table_value_cache_path,
            table_info_cache_path=table_info_cache_path,
        )
        db_path = os.path.join(database_dir, db_id, f"{db_id}.sqlite")

        examples.append(
            _build_example(
                uid=f"{db_id}::{idx}",
                index=idx,
                data_source=data_source,
                db_id=db_id,
                schema=input_seq_dict["schema"],
                question=input_seq_dict["question"],
                hint=input_seq_dict["hint"],
                gold_sql=gold_sql,
                db_path=db_path,
                gold_execution_result=_extract_existing_gold_execution_result(raw_example),
            )
        )

    return _attach_gold_execution_results(examples)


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

        db_path = os.path.join(synsql_dir, "databases", db_id, f"{db_id}.sqlite")
        schema = extract_synsql_schema(row_dict.get("prompt"))
        hint = str(row_dict.get("external_knowledge", "") or "").strip()

        examples.append(
            _build_example(
                uid=f"{db_id}::{idx}",
                index=idx,
                data_source="sdpo_seed_synsql",
                db_id=db_id,
                schema=schema,
                question=question,
                hint=hint,
                gold_sql=gold_sql,
                db_path=db_path,
                gold_execution_result=_extract_existing_gold_execution_result(row_dict),
            )
        )

    return _attach_gold_execution_results(examples)


def load_bird_seed_examples(
    data_dir: str = "data/BIRD",
    split: str = "train",
    sample_size: int = 1000,
    seed: int = 42,
    data_file: Optional[str] = None,
    database_dir: Optional[str] = None,
) -> List[Dict[str, Any]]:
    if split not in {"train", "dev"}:
        raise ValueError(f"Unsupported BIRD split: {split}")

    resolved_data_file = data_file or _resolve_first_existing(
        [
            os.path.join(data_dir, split, f"{split}.json"),
            os.path.join(data_dir, f"{split}.json"),
        ]
    )
    if not resolved_data_file:
        raise FileNotFoundError(f"Unable to locate BIRD {split} data file under {data_dir}")

    resolved_database_dir = database_dir or _resolve_first_existing(
        [
            os.path.join(data_dir, split, f"{split}_databases"),
            os.path.join(data_dir, f"{split}_databases"),
            os.path.join(data_dir, "database"),
        ]
    )
    if not resolved_database_dir:
        raise FileNotFoundError(f"Unable to locate BIRD database directory under {data_dir}")

    table_info_cache_path = _resolve_first_existing(
        [
            os.path.join(data_dir, split, f"{split}_tables.json"),
            os.path.join(data_dir, f"{split}_tables.json"),
            os.path.join(data_dir, "bird_db_id2db_info.json"),
        ]
    )
    if not table_info_cache_path:
        raise FileNotFoundError(f"Unable to locate BIRD table info cache under {data_dir}")

    table_value_cache_path = _resolve_first_existing(
        [
            os.path.join(data_dir, split, f"bird{split}_db_id2sampled_db_values.json"),
            os.path.join(data_dir, f"bird{split}_db_id2sampled_db_values.json"),
            os.path.join(data_dir, "bird_db_id2sampled_db_values.json"),
        ]
    )
    if not table_value_cache_path:
        table_value_cache_path = os.path.join(data_dir, f"bird{split}_db_id2sampled_db_values.json")

    with open(resolved_data_file, "r", encoding="utf-8") as handle:
        raw_examples = json.load(handle)
    raw_examples = _sample_examples(list(raw_examples), sample_size=sample_size, seed=seed)

    return _build_prompted_examples(
        raw_examples=raw_examples,
        data_source="sdpo_seed_bird",
        dataset_name="bird",
        database_dir=resolved_database_dir,
        table_value_cache_path=table_value_cache_path,
        table_info_cache_path=table_info_cache_path,
    )


def load_spider_seed_examples(
    data_dir: str = "data/Spider",
    split: str = "train",
    sample_size: int = 1000,
    seed: int = 42,
    data_file: Optional[str] = None,
    database_dir: Optional[str] = None,
) -> List[Dict[str, Any]]:
    if split == "train":
        if data_file:
            candidate_files = [data_file]
        else:
            candidate_files = [
                os.path.join(data_dir, "train_spider.json"),
                os.path.join(data_dir, "train_others.json"),
            ]
        raw_examples: List[Dict[str, Any]] = []
        for candidate in candidate_files:
            if candidate and os.path.isfile(candidate):
                with open(candidate, "r", encoding="utf-8") as handle:
                    raw_examples.extend(json.load(handle))
        if not raw_examples:
            raise FileNotFoundError(f"Unable to locate Spider train data under {data_dir}")
    elif split in {"dev", "test"}:
        resolved_data_file = data_file or os.path.join(data_dir, f"{split}.json")
        if not os.path.isfile(resolved_data_file):
            raise FileNotFoundError(f"Spider {split} data file not found: {resolved_data_file}")
        with open(resolved_data_file, "r", encoding="utf-8") as handle:
            raw_examples = json.load(handle)
    else:
        raise ValueError(f"Unsupported Spider split: {split}")

    resolved_database_dir = database_dir or _resolve_first_existing(
        [
            os.path.join(data_dir, "database"),
            os.path.join(data_dir, "test_database"),
        ]
    )
    if not resolved_database_dir:
        raise FileNotFoundError(f"Unable to locate Spider database directory under {data_dir}")

    table_info_cache_path = _resolve_first_existing(
        [
            os.path.join(data_dir, "tables.json"),
            os.path.join(data_dir, f"spider{split}_db_id2db_info.json"),
        ]
    )
    if not table_info_cache_path:
        raise FileNotFoundError(f"Unable to locate Spider table info cache under {data_dir}")

    table_value_cache_path = os.path.join(data_dir, f"spider{split}_db_id2sampled_db_values.json")
    raw_examples = _sample_examples(list(raw_examples), sample_size=sample_size, seed=seed)

    return _build_prompted_examples(
        raw_examples=raw_examples,
        data_source="sdpo_seed_spider",
        dataset_name="spider-dev",
        database_dir=resolved_database_dir,
        table_value_cache_path=table_value_cache_path,
        table_info_cache_path=table_info_cache_path,
    )


def build_seed_record(example: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "data_source": example["data_source"],
        "uid": example["uid"],
        "__num_turns__": 1,
        "prompt_deduction": build_sdpo_messages(
            build_deduction_prompt(example["schema"], example["question"], example["hint"], example["gold_sql"])
        ),
        "prompt_induction": build_sdpo_messages(
            build_induction_prompt(
                example["schema"],
                example["question"],
                example["hint"],
                example["gold_execution_result"],
            )
        ),
        "prompt_elicit": build_elicit_messages(
            example["schema"],
            example["question"],
            example["hint"],
        ),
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
            "stage1_teacher_gt_exec_block": _wrap_teacher_block(
                "## Teacher-Only Privileged Gold Execution Result",
                example["gold_execution_result"],
            ),
            "stage2_teacher_gt_query_block": _wrap_teacher_block(
                "## Teacher-Only Privileged Gold SQL",
                f"```sql\n{example['gold_sql']}\n```",
            ),
            "db_path": example["db_path"],
        },
    }


def load_sdpo_seed_records(
    dataset_source: str = "synsql",
    data_dir: Optional[str] = None,
    split: Optional[str] = None,
    sample_size: int = 5000,
    seed: int = 42,
    data_file: Optional[str] = None,
    database_dir: Optional[str] = None,
    synsql_dir: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    dataset_source = dataset_source.lower()

    if dataset_source == "synsql":
        resolved_data_dir = data_dir or synsql_dir or "data/SynSQL-2.5M"
        resolved_split = split or "full"
        examples = load_synsql_seed_examples(
            synsql_dir=resolved_data_dir,
            split=resolved_split,
            sample_size=sample_size,
            seed=seed,
        )
    elif dataset_source == "bird":
        resolved_data_dir = data_dir or "data/BIRD"
        resolved_split = split or "train"
        examples = load_bird_seed_examples(
            data_dir=resolved_data_dir,
            split=resolved_split,
            sample_size=sample_size,
            seed=seed,
            data_file=data_file,
            database_dir=database_dir,
        )
    elif dataset_source == "spider":
        resolved_data_dir = data_dir or "data/Spider"
        resolved_split = split or "train"
        examples = load_spider_seed_examples(
            data_dir=resolved_data_dir,
            split=resolved_split,
            sample_size=sample_size,
            seed=seed,
            data_file=data_file,
            database_dir=database_dir,
        )
    else:
        raise ValueError(f"Unsupported dataset_source: {dataset_source}")

    records = [build_seed_record(example) for example in examples]
    metadata = {
        "dataset_type": f"sdpo_seed_{dataset_source}",
        "dataset_source": dataset_source,
        "num_seed_examples": len(examples),
        "num_records": len(records),
        "split": resolved_split,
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
