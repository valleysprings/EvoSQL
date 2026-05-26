"""
Self-evolve for SQL generation task.

Usage:
    python src/run.py \
        --model models/qwen3-30b \
        --dataset spider \
        --output results/self-evolve-sql/qwen3-30b \
        --K 8 --M 4 --T 5
"""

# Start import timing immediately
import time as _time
_import_start = _time.time()

import sys
import os
import json
import csv
import glob
import pickle
import urllib.request

# Add parent directories to path for imports
current_dir = os.path.dirname(__file__)
project_root = os.path.join(current_dir, '..')
sys.path.insert(0, project_root)
sys.path.insert(0, os.path.join(project_root, 'src'))

# Import multi-turn evolve modules
from variants.self_evolve import SelfEvolve
from variants.co_evolve import CoEvolve

# Import dataset loaders
from utils.preprocess.dataloader import get_dataset_loader

# Import argument parser
from utils.parser.args import (
    parse_args,
    load_yaml_config,
    require_config_float,
    require_config_int,
)

# Import centralized config
from config import get_effective_model_name

# Import loggers
from utils.logger import TimeLogger, ProgressLogger, set_global_time_logger

# Import grid evaluation functions
from utils.eval.grid_eval import run_grid_eval, _run_evolve_on_data

# Record import time
_import_duration = _time.time() - _import_start


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off", ""}


def _co_evolve_critic_type(args):
    env_suffix = os.environ.get("CRITIC_LOG_SUFFIX")
    if env_suffix:
        return env_suffix

    critic_mode = os.environ.get("CRITIC_MODE") or getattr(args, "critic_mode", None) or "group"
    if critic_mode in {"group-cluster-no-score", "pairwise-reward"}:
        return critic_mode

    critic_prompt = getattr(args, "group_critic_prompt", None) or os.environ.get("CRITIC_PROMPT")
    if critic_prompt and str(critic_prompt).strip():
        return f"{critic_mode}-{critic_prompt}"

    return critic_mode


def _flatten_timing_summary(summary, prefix="timing", numeric_only=False):
    flat = {}
    for phase, stats in summary.items():
        key = str(phase).replace("/", "_")
        if isinstance(stats, dict):
            for stat_name, value in stats.items():
                if isinstance(value, (int, float)):
                    flat[f"{prefix}/{key}/{stat_name}"] = value
                elif isinstance(value, str) and not numeric_only:
                    flat[f"{prefix}/{key}/{stat_name}"] = value
        elif isinstance(stats, (int, float)):
            flat[f"{prefix}/{key}"] = stats
        elif isinstance(stats, str) and not numeric_only:
            flat[f"{prefix}/{key}"] = stats
    return flat


def _add_numeric_metric(metrics, key, value):
    if value is None:
        return
    try:
        if value == "N/A":
            return
        metrics[key] = float(value)
    except (TypeError, ValueError):
        return


def _metric_key(value):
    return str(value).replace("/", "_").replace(":", "_").replace(" ", "_")


def _resolve_config_value(value):
    if isinstance(value, str):
        return value.replace("${PROJECT_ROOT}", os.path.abspath(project_root))
    return value


def _multi_turn_run_label(args):
    env_label = os.environ.get("RUN_LABEL")
    if env_label:
        return env_label

    if args.method == "self-evolve":
        prompt_style = getattr(args, "prompt_style", "exec")
        label = f"self-evolve_{prompt_style}" if prompt_style else "self-evolve"
        if getattr(args, "use_cluster_mode", False):
            label = f"{label}_cluster"
        return label

    if args.method == "co-evolve":
        # Experience/router/auxiliary-SQL branch is disabled; keep outputs under
        # the standard co-evolve label even if --use-experience is passed.
        if _env_flag("CO_EVOLVE_CRITIC_IN_RUN_LABEL", default=False):
            label = f"co-evolve_{_co_evolve_critic_type(args)}"
        else:
            label = "co-evolve"
        if getattr(args, "use_gold_answer_for_teacher", False):
            label = f"{label}-gold"
        return label

    return args.method


def _multi_turn_problem_csv_suffix(args):
    if getattr(args, "method", "") == "co-evolve" and _env_flag("CO_EVOLVE_CRITIC_IN_RUN_LABEL", default=False):
        explicit_suffix = getattr(args, "log_suffix", "")
        if explicit_suffix and explicit_suffix != _co_evolve_critic_type(args):
            return explicit_suffix
        return ""

    if getattr(args, "log_suffix", ""):
        return args.log_suffix

    if getattr(args, "method", "") == "self-evolve":
        return os.environ.get("LOG_SUFFIX", "")

    for env_name in ("LOG_SUFFIX", "CRITIC_LOG_SUFFIX", "CRITIC_MODE"):
        value = os.environ.get(env_name)
        if value:
            if env_name != "CRITIC_MODE":
                return value
            break

    critic_mode = os.environ.get("CRITIC_MODE", "group")
    if critic_mode in {"group-cluster-no-score", "pairwise-reward"}:
        return critic_mode

    critic_prompt = getattr(args, "group_critic_prompt", None) or os.environ.get("CRITIC_PROMPT")
    if critic_prompt and str(critic_prompt).strip():
        return f"{critic_mode}-{critic_prompt}"

    return critic_mode


def _build_problem_csv_dir(args, limit_prefix, model_tag, m_value=None):
    if args.method == "single" or getattr(args, "single_turn_log_root", False):
        path_parts = ["logs", "single_turn", limit_prefix, args.dataset, model_tag]
        if getattr(args, "log_suffix", ""):
            path_parts.append(args.log_suffix)
        return os.path.join(*path_parts)

    path_parts = [
        "logs",
        "multi_turn",
        limit_prefix,
        _multi_turn_run_label(args),
    ]
    if m_value is not None:
        path_parts.append(f"M{m_value}")
    path_parts.extend([args.dataset, model_tag])
    log_suffix = _multi_turn_problem_csv_suffix(args)
    if log_suffix:
        path_parts.append(log_suffix)
    return os.path.join(*path_parts)


def _load_inference_wandb_config():
    path = os.path.abspath(os.path.join(project_root, "src", "config", "log.yaml"))
    defaults = {
        "project_name": os.environ.get("WANDB_INFERENCE_PROJECT") or os.environ.get("WANDB_PROJECT"),
        "entity": os.environ.get("WANDB_INFERENCE_ENTITY") or os.environ.get("WANDB_ENTITY"),
        "mode": "offline",
        "log_config_path": path,
    }
    try:
        import yaml
        with open(path, "r") as f:
            data = yaml.safe_load(f) or {}
        config = data.get("logging", {}).get("inference_wandb", {}) or {}
    except Exception as exc:
        print(f"[wandb] failed to read inference config from {path}: {exc}")
        return defaults

    merged = defaults.copy()
    for key, value in config.items():
        merged[key] = _resolve_config_value(value)
    return merged


def _summarize_values(metrics, prefix, values):
    values = [float(v) for v in values if isinstance(v, (int, float))]
    if not values:
        return
    metrics[f"{prefix}/count"] = len(values)
    metrics[f"{prefix}/sum"] = sum(values)
    metrics[f"{prefix}/mean"] = sum(values) / len(values)
    metrics[f"{prefix}/min"] = min(values)
    metrics[f"{prefix}/max"] = max(values)


def _collect_grid_metrics(output_dir):
    metrics = {}
    for path in glob.glob(os.path.join(output_dir, "grid_search_results_*.csv")):
        mode = os.path.basename(path).replace("grid_search_results_", "").replace(".csv", "")
        try:
            with open(path, newline="") as f:
                for row in csv.DictReader(f):
                    m = row.get("M", "unknown")
                    t = row.get("T", "unknown")
                    k = row.get("K", "unknown")
                    row_prefix = f"eval/{mode}/M{m}/T{t}/K{k}"
                    for name, value in row.items():
                        if name in {"M", "T", "K"}:
                            continue
                        try:
                            numeric_value = float(value)
                        except (TypeError, ValueError):
                            continue
                        metrics[f"{row_prefix}/{name}"] = numeric_value
                        best_key = f"eval/{mode}/best/{name}"
                        metrics[best_key] = max(metrics.get(best_key, float("-inf")), numeric_value)
        except Exception as exc:
            print(f"[wandb] failed to collect grid metrics from {path}: {exc}")

    return {k: v for k, v in metrics.items() if v != float("-inf")}


def _collect_result_json_metrics(output_dir):
    metrics = {}
    sql_lengths = []
    rollout_counts = []
    syntax_valid = []
    has_result = []
    timeouts = []
    result_rows = []

    for path in glob.glob(os.path.join(output_dir, "**", "*_results.json"), recursive=True):
        try:
            with open(path, "r") as f:
                data = json.load(f)
        except Exception as exc:
            print(f"[wandb] failed to collect result metrics from {path}: {exc}")
            continue

        if not isinstance(data, list):
            continue

        rel = os.path.relpath(path, output_dir).replace(os.sep, "/").replace(".json", "")
        prefix = f"results/{rel}"
        metrics[f"{prefix}/num_problems"] = len(data)

        local_rollout_counts = []
        local_syntax = []
        local_has_result = []
        local_timeouts = []

        for item in data:
            pred_sqls = item.get("pred_sqls") or []
            exec_infos = item.get("exec_infos") or []
            local_rollout_counts.append(len(pred_sqls))
            rollout_counts.append(len(pred_sqls))
            for sql in pred_sqls:
                if isinstance(sql, str):
                    sql_lengths.append(len(sql))
            for info in exec_infos:
                if not isinstance(info, dict):
                    continue
                local_syntax.append(1 if info.get("syntax_valid") else 0)
                local_has_result.append(1 if info.get("has_result") else 0)
                local_timeouts.append(1 if info.get("timeout") else 0)
                syntax_valid.append(1 if info.get("syntax_valid") else 0)
                has_result.append(1 if info.get("has_result") else 0)
                timeouts.append(1 if info.get("timeout") else 0)
                if isinstance(info.get("num_rows"), (int, float)):
                    result_rows.append(info["num_rows"])

        _summarize_values(metrics, f"{prefix}/rollout_count", local_rollout_counts)
        _summarize_values(metrics, f"{prefix}/syntax_valid", local_syntax)
        _summarize_values(metrics, f"{prefix}/has_result", local_has_result)
        _summarize_values(metrics, f"{prefix}/timeout", local_timeouts)

    _summarize_values(metrics, "rollout/count_per_problem", rollout_counts)
    _summarize_values(metrics, "rollout/sql_char_length", sql_lengths)
    _summarize_values(metrics, "rollout/syntax_valid", syntax_valid)
    _summarize_values(metrics, "rollout/has_result", has_result)
    _summarize_values(metrics, "rollout/timeout", timeouts)
    _summarize_values(metrics, "rollout/result_rows", result_rows)
    return metrics


def _collect_checkpoint_metrics(output_dir):
    metrics = {}
    checkpoint_paths = glob.glob(os.path.join(output_dir, "**", "checkpoints", "problems_iter_*.pkl"), recursive=True)
    if not checkpoint_paths:
        return metrics

    by_group = {}
    for path in checkpoint_paths:
        parent = os.path.dirname(os.path.dirname(path))
        by_group.setdefault(parent, []).append(path)

    for parent, paths in by_group.items():
        latest = sorted(paths, key=lambda p: int(os.path.basename(p).split("problems_iter_")[-1].split(".")[0]))[-1]
        try:
            with open(latest, "rb") as f:
                problems = pickle.load(f)
        except Exception as exc:
            print(f"[wandb] failed to collect checkpoint metrics from {latest}: {exc}")
            continue

        rel = os.path.relpath(parent, output_dir).replace(os.sep, "/")
        prefix = f"checkpoint/{rel}"
        early_stopped = []
        early_iters = []
        utilities = []
        confidences = []
        raw_scores = []
        input_tokens = []
        output_tokens = []
        total_tokens = []
        finish_stop = []
        candidate_counts = []

        for problem in problems:
            pool = getattr(problem, "pool", None)
            if pool is None:
                continue
            early_stopped.append(1 if getattr(pool, "early_stopped", False) else 0)
            if getattr(pool, "early_stop_iter", None) is not None:
                early_iters.append(pool.early_stop_iter)
            candidates = list(getattr(pool, "candidates", []) or [])
            candidate_counts.append(len(candidates))
            for cand in candidates:
                for attr, values in [
                    ("utility", utilities),
                    ("confidence", confidences),
                    ("raw_score", raw_scores),
                ]:
                    value = getattr(cand, attr, None)
                    if isinstance(value, (int, float)):
                        values.append(value)
                meta = getattr(cand, "llm_metadata", None) or {}
                for key, values in [
                    ("input_token_count", input_tokens),
                    ("output_token_count", output_tokens),
                    ("total_token_count", total_tokens),
                ]:
                    value = meta.get(key)
                    if isinstance(value, (int, float)):
                        values.append(value)
                if "finish_reason" in meta:
                    finish_stop.append(1 if meta.get("finish_reason") == "stop" else 0)

        _summarize_values(metrics, f"{prefix}/early_stopped", early_stopped)
        _summarize_values(metrics, f"{prefix}/early_stop_iter", early_iters)
        _summarize_values(metrics, f"{prefix}/candidate_count", candidate_counts)
        _summarize_values(metrics, f"{prefix}/utility", utilities)
        _summarize_values(metrics, f"{prefix}/confidence", confidences)
        _summarize_values(metrics, f"{prefix}/raw_score", raw_scores)
        _summarize_values(metrics, f"{prefix}/input_tokens", input_tokens)
        _summarize_values(metrics, f"{prefix}/output_tokens", output_tokens)
        _summarize_values(metrics, f"{prefix}/total_tokens", total_tokens)
        _summarize_values(metrics, f"{prefix}/finish_reason_stop", finish_stop)

    return metrics


def _collect_vllm_serving_metrics(output_dir):
    metrics_url = (
        os.environ.get("VLLM_METRICS_URL")
        or os.environ.get("VLLM_SERVING_METRICS_URL")
    )
    if not metrics_url:
        return {}

    timeout = float(os.environ.get("VLLM_METRICS_TIMEOUT", "3"))
    try:
        with urllib.request.urlopen(metrics_url, timeout=timeout) as response:
            payload = response.read().decode("utf-8", errors="replace")
    except Exception as exc:
        print(f"[wandb] failed to collect vLLM serving metrics from {metrics_url}: {exc}")
        return {}

    snapshot_path = os.path.join(output_dir, "vllm_serving_metrics.prom")
    try:
        with open(snapshot_path, "w") as f:
            f.write(payload)
    except Exception as exc:
        print(f"[wandb] failed to save vLLM serving metrics snapshot: {exc}")

    metrics = {}
    max_series = int(os.environ.get("VLLM_METRICS_MAX_SERIES", "200"))
    series_count = 0

    for line in payload.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or " " not in line:
            continue
        metric_name, raw_value = line.split(None, 1)
        if not metric_name.startswith("vllm:"):
            continue
        raw_value = raw_value.split()[0]
        try:
            value = float(raw_value)
        except ValueError:
            continue

        base_name = metric_name.split("{", 1)[0]
        key = f"vllm_serving/{_metric_key(base_name)}"
        metrics[key] = metrics.get(key, 0.0) + value

        if "{" in metric_name and series_count < max_series:
            labels = metric_name.split("{", 1)[1].rstrip("}")
            label_suffix = "_".join(
                _metric_key(part.replace('"', "").replace("=", "_"))
                for part in labels.split(",")
                if part and not part.startswith("model_name=")
            )
            if label_suffix:
                metrics[f"{key}/{label_suffix}"] = value
                series_count += 1

    metrics["vllm_serving/series_logged"] = series_count
    return metrics


def collect_inference_metrics(output_dir):
    metrics = {}
    metrics.update(_collect_grid_metrics(output_dir))
    metrics.update(_collect_result_json_metrics(output_dir))
    metrics.update(_collect_checkpoint_metrics(output_dir))
    metrics.update(_collect_vllm_serving_metrics(output_dir))
    return metrics


def maybe_log_inference_wandb(args, time_logger, model_tag, limit_prefix):
    """Upload vLLM inference timing to W&B."""
    if not _env_flag("WANDB_INFERENCE_LOG", default=True):
        return

    from config import get_backend

    backend = get_backend()
    if backend != "vllm" and not _env_flag("WANDB_INFERENCE_LOG_NON_VLLM", default=False):
        return

    try:
        import wandb
    except Exception as exc:
        print(f"[wandb] inference timing skipped: {exc}")
        return

    inference_wandb_config = _load_inference_wandb_config()
    project = os.environ.get("WANDB_INFERENCE_PROJECT", inference_wandb_config.get("project_name"))
    entity = os.environ.get("WANDB_INFERENCE_ENTITY", inference_wandb_config.get("entity"))
    mode = os.environ.get("WANDB_INFERENCE_MODE") or (
        "online" if args.debug else inference_wandb_config.get("mode", "offline")
    )
    run_id = os.environ.get("WANDB_INFERENCE_RUN_ID")
    run_name = os.environ.get(
        "WANDB_INFERENCE_RUN_NAME",
        f"{model_tag}-{args.dataset}-{args.method}-{limit_prefix.rstrip('/') or 'full'}",
    )

    summary = time_logger.get_summary()
    inference_metrics = collect_inference_metrics(args.output)
    time_logger.save_summary()

    log_config_path = inference_wandb_config.get(
        "log_config_path",
        os.path.abspath(os.path.join(project_root, "src", "config", "log.yaml")),
    )
    config = {
        "model": args.model,
        "model_tag": model_tag,
        "dataset": args.dataset,
        "split": args.split,
        "method": args.method,
        "version": os.environ.get("VERSION", args.method),
        "limit": args.limit,
        "K": args.K,
        "M": args.M,
        "M_list": args.M_list,
        "T": args.T,
        "tp_size": args.tp_size,
        "dtype": args.dtype,
        "backend": backend,
        "output": args.output,
        "training_mode": args.training,
        "use_gold_answer_for_teacher": args.use_gold_answer_for_teacher,
        "enable_thinking": args.enable_thinking,
        "log_config_path": log_config_path,
        "inference_wandb_config": inference_wandb_config,
        "wandb_inference_project": project,
        "wandb_inference_entity": entity,
        "wandb_inference_mode": mode,
        "vllm_metrics_url": os.environ.get("VLLM_METRICS_URL") or os.environ.get("VLLM_SERVING_METRICS_URL"),
    }

    init_kwargs = {
        "project": project,
        "entity": entity,
        "name": run_name,
        "config": config,
        "job_type": "inference",
        "mode": mode,
    }
    if run_id:
        init_kwargs["id"] = run_id
        init_kwargs["resume"] = "allow"

    try:
        run = wandb.init(**init_kwargs)
    except Exception as exc:
        print(f"[wandb] inference timing upload skipped: {exc}")
        return

    try:
        run.log(_flatten_timing_summary(summary, numeric_only=True))
        if inference_metrics:
            run.log(inference_metrics)
        run.summary.update(_flatten_timing_summary(summary, prefix="summary_timing"))
        run.summary.update({f"summary_{k}": v for k, v in inference_metrics.items()})

        for filename in (
            "timing.jsonl",
            "timing_summary.json",
            "grid_search_results_strict.csv",
            "grid_search_results_permute.csv",
            "vllm_serving_metrics.prom",
        ):
            path = os.path.join(args.output, filename)
            if os.path.exists(path):
                wandb.save(path, base_path=args.output)

        summary_path = os.path.join(args.output, "timing_summary.json")
        if os.path.exists(summary_path):
            with open(summary_path, "r") as f:
                run.summary["timing_summary"] = json.load(f)
    except Exception as exc:
        print(f"[wandb] inference timing upload failed: {exc}")
    finally:
        wandb.finish()


def main():
    args = parse_args()
    args.model = get_effective_model_name(args.model)

    # Set enable_thinking override if provided via command line
    if args.enable_thinking is not None:
        from config import set_enable_thinking_override
        set_enable_thinking_override(args.enable_thinking)

    # Select dataset loader
    dataset_loader = get_dataset_loader(args.dataset)
    dataset_kwargs = {
        'split': args.split,
        'data_dir': args.data_dir,
        'database_path': args.database_path,
        'limit': args.limit
    }

    # Parse M values
    if args.M_list:
        M_values = [int(m.strip()) for m in args.M_list.split(',')]
    else:
        M_values = [args.M]

    # Build path components for logging
    limit_prefix = f"limit{args.limit}" if args.limit else "full"
    model_tag = args.model_tag or os.path.basename((args.model or "openai-model").rstrip('/'))
    preferred_problem_csv_M = None
    if args.method != "single" and not getattr(args, "single_turn_log_root", False):
        preferred_problem_csv_M = 4 if 4 in M_values else M_values[-1]
    args.problem_csv_dir = _build_problem_csv_dir(
        args, limit_prefix, model_tag, preferred_problem_csv_M
    )

    # Helper function to apply sharding
    def apply_sharding(dataset, shard_id, num_shards, logger):
        if shard_id is None or num_shards is None:
            return dataset
        total = len(dataset)
        shard_size = (total + num_shards - 1) // num_shards
        start = shard_id * shard_size
        end = min(start + shard_size, total)
        logger.info(f"Sharding: shard {shard_id}/{num_shards}, samples {start}-{end} of {total}")
        return dataset[start:end]

    # Create output directory
    os.makedirs(args.output, exist_ok=True)

    # Create loggers
    time_logger = TimeLogger(log_dir=args.output, enabled=True)
    set_global_time_logger(time_logger)

    logger = ProgressLogger(
        verbose=True,
        debug=args.debug,
        log_dir=args.output if args.debug else None,
    )

    # Log import time
    time_logger.log_instant('import', _import_duration)

    # Early exit for eval-only mode
    if args.eval_only:
        best_of_n_context = None
        if getattr(args, "best_of_k_rerank", False):
            logger.info("Eval-only mode: loading model for best-of-K rerank; skipping inference")
            if args.method == "co-evolve":
                evolve = CoEvolve(
                    args=args,
                    logger=logger,
                    time_logger=time_logger,
                    limit_prefix=limit_prefix,
                    model_tag=model_tag,
                    method_tag=_multi_turn_run_label(args),
                )
            else:
                method_tag = "single_turn" if args.method == "single" else _multi_turn_run_label(args)
                evolve = SelfEvolve(
                    args=args,
                    logger=logger,
                    time_logger=time_logger,
                    limit_prefix=limit_prefix,
                    model_tag=model_tag,
                    method_tag=method_tag,
                )
            with time_logger.time('model_load'):
                evolve.setup()
            eval_config = load_yaml_config(getattr(args, "config", None))
            bestofk_max_tokens = require_config_int(
                eval_config,
                "evaluation",
                "best_of_k_max_tokens",
                env_name="TTS2_BESTOFK_MAX_TOKENS",
            )
            bestofk_temperature = require_config_float(
                eval_config,
                "evaluation",
                "best_of_k_temperature",
                env_name="TTS2_BESTOFK_TEMPERATURE",
            )
            best_of_n_context = {
                "render_prompt_fn": evolve.render_prompt,
                "critic_llm": getattr(evolve, "llm", None) or getattr(evolve, "critic_llm", None),
                "temperature": bestofk_temperature,
                "max_tokens": bestofk_max_tokens,
                "time_logger": time_logger,
                "llm_logger": getattr(evolve, "llm_logger", None),
            }
            logger.info(
                "Best-of-K config: "
                f"max_tokens={bestofk_max_tokens}"
            )
        else:
            logger.info("Eval-only mode: skipping model loading and inference")
        from utils.eval.grid_eval import build_eval_k_values, run_grid_search_evaluation
        eval_K_values = build_eval_k_values(args.K)
        run_grid_search_evaluation(
            base_dir=args.output,
            dataset=args.dataset,
            data_dir=args.data_dir,
            database_path=args.database_path,
            M_values=M_values,
            T=args.T,
            K_values=eval_K_values,
            logger=logger,
            limit=args.limit,
            num_workers=args.num_workers,
            problem_csv_dir=args.problem_csv_dir,
            greedy_selection=(
                "first_valid" if getattr(args, "method", "") == "self-evolve" else "first"
            ),
            best_of_n_context=best_of_n_context,
        )
        logger.section("COMPLETED")
        return

    # Run based on method
    if args.method == "single":
        # Single turn is just T=1 iteration with no evolution
        time_logger.set_method('single')
        logger.section("Single-Turn Text2SQL (T=1)")
        logger.info(f"K: {args.K} candidates")

        # Use self-evolve engine with T=1
        evolve = SelfEvolve(
            args=args,
            logger=logger,
            time_logger=time_logger,
            limit_prefix=limit_prefix,
            model_tag=model_tag,
            method_tag="single_turn",
        )

        with time_logger.time('model_load'):
            evolve.setup()

        logger.info("Loading dataset...")
        with time_logger.time('dataset_load'):
            dataset = dataset_loader(**dataset_kwargs)
            dataset = apply_sharding(dataset, args.shard_id, args.num_shards, logger)

        # Override T=1, M=[1] for single turn
        args.T = 1
        run_grid_eval(args, evolve, dataset, [1], time_logger, logger)
        maybe_log_inference_wandb(args, time_logger, model_tag, limit_prefix)

    elif args.method == "self-evolve":
        time_logger.set_method('self-evolve')

        # Infer selection strategy from prompt style
        selection_strategy = "random" if args.prompt_style == "no_exec" else "exec_first"
        args.selection_strategy = selection_strategy
        agg_mode = "Markovian (last round)" if args.markovian else "Full history"

        logger.section("Self-Evolve")
        logger.info(f"Prompt style: {args.prompt_style} (selection: {selection_strategy})")
        logger.info(f"Aggregation: {agg_mode}")
        if len(M_values) > 1:
            logger.info(f"Multi-M mode: M = {M_values}")

        prompt_style = getattr(args, 'prompt_style', 'exec')
        if getattr(args, 'single_turn_log_root', False):
            method_tag = "single_turn"
        else:
            method_tag = f"self-evolve_{prompt_style}" if prompt_style else "self-evolve"
            if getattr(args, "use_cluster_mode", False):
                method_tag = f"{method_tag}_cluster"

        evolve = SelfEvolve(
            args=args,
            logger=logger,
            time_logger=time_logger,
            limit_prefix=limit_prefix,
            model_tag=model_tag,
            method_tag=method_tag,
        )

        with time_logger.time('model_load'):
            evolve.setup()

        logger.info("Loading dataset...")
        with time_logger.time('dataset_load'):
            dataset = dataset_loader(**dataset_kwargs)
            dataset = apply_sharding(dataset, args.shard_id, args.num_shards, logger)

        run_grid_eval(args, evolve, dataset, M_values, time_logger, logger)
        maybe_log_inference_wandb(args, time_logger, model_tag, limit_prefix)

    elif args.method == "co-evolve":
        time_logger.set_method('co-evolve')

        logger.section("Co-Evolve (Critic-guided)")
        if args.critic_model and args.critic_model != args.model:
            logger.info(f"Dual model mode: generator={args.model}, critic={args.critic_model}")
        if args.use_experience:
            logger.warning("Experience/router/auxiliary-SQL branch is disabled; ignoring --use-experience.")
        if args.training:
            teacher_mode = "gold+env" if args.use_gold_answer_for_teacher else "env-only"
            logger.info(f"Training mode enabled (teacher feedback: {teacher_mode})")
        if len(M_values) > 1:
            logger.info(f"Multi-M mode: M = {M_values}")

        co_evolve_method_tag = _multi_turn_run_label(args)
        evolve = CoEvolve(
            args=args,
            logger=logger,
            time_logger=time_logger,
            limit_prefix=limit_prefix,
            model_tag=model_tag,
            method_tag=co_evolve_method_tag,
        )

        with time_logger.time('model_load'):
            evolve.setup()

        logger.info("Loading dataset...")
        with time_logger.time('dataset_load'):
            dataset = dataset_loader(**dataset_kwargs)
            dataset = apply_sharding(dataset, args.shard_id, args.num_shards, logger)

        run_grid_eval(args, evolve, dataset, M_values, time_logger, logger)
        maybe_log_inference_wandb(args, time_logger, model_tag, limit_prefix)


if __name__ == "__main__":
    main()
