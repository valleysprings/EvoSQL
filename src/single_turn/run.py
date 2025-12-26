"""
Single-Turn Text2SQL: Inference + Evaluation Pipeline.

Usage:
    python src/single_turn/run.py \
        --model models/qwen3-4b \
        --dataset bird \
        --output eval_tmp/single_turn/qwen3-4b/bird \
        --gpu_ids 0,1 \
        --n 16
"""

import argparse
import json
import os
import sys

# Add paths for imports
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


# Module-level class for multiprocessing pickle compatibility
class InferenceArgs:
    """Arguments for inference worker (must be at module level for pickling)."""
    def __init__(self, model, dataset, db_path, table_value_cache, table_info_cache, temperature, n, think_mode, debug=False, debug_log_dir=None):
        self.nl2sql_ckpt_path = model
        self.dataset_name = dataset
        self.database_path = db_path
        self.table_value_cache_path = table_value_cache
        self.table_info_cache_path = table_info_cache
        self.temperature = temperature
        self.n = n
        self.think_mode = think_mode
        self.debug = debug
        self.debug_log_dir = debug_log_dir


def run_inference(args, pred_file):
    """Run inference using inference_dp."""
    from inference_dp import worker_process
    import multiprocessing

    # Parse GPU IDs
    gpu_ids = [int(x) for x in args.gpu_ids.split(',')]
    num_gpus = len(gpu_ids)

    print(f"\n[Inference] Starting with {num_gpus} GPUs: {gpu_ids}")

    # Load dataset
    with open(args.input_file, 'r') as f:
        input_dataset = json.load(f)

    if args.limit > 0:
        input_dataset = input_dataset[:args.limit]
        print(f"[Inference] Limited to {len(input_dataset)} samples")

    # Create args for worker (use absolute paths for multiprocessing compatibility)
    def to_abs(path):
        return os.path.abspath(path) if path and not os.path.isabs(path) else path

    opt = InferenceArgs(
        model=to_abs(args.model),
        dataset=args.dataset,
        db_path=to_abs(args.db_path),
        table_value_cache=to_abs(args.table_value_cache),
        table_info_cache=to_abs(args.table_info_cache),
        temperature=args.temperature,
        n=args.n,
        think_mode=args.think_mode,
        debug=getattr(args, 'debug', False),
        debug_log_dir=to_abs(args.output) if getattr(args, 'debug', False) else None
    )

    # Split data into chunks
    total_samples = len(input_dataset)
    chunk_size = (total_samples + num_gpus - 1) // num_gpus
    data_chunks = [input_dataset[i:i+chunk_size] for i in range(0, total_samples, chunk_size)]

    print(f"[Inference] Processing {total_samples} samples in {len(data_chunks)} chunks")

    # Run workers
    manager = multiprocessing.Manager()
    return_dict = manager.dict()

    processes = []
    for worker_id, (gpu_id, data_chunk) in enumerate(zip(gpu_ids, data_chunks)):
        if not data_chunk:
            continue
        p = multiprocessing.Process(
            target=worker_process,
            args=(gpu_id, data_chunk, opt, return_dict, worker_id)
        )
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

    # Merge results
    all_results = []
    for worker_id in range(len(data_chunks)):
        if worker_id in return_dict:
            all_results.extend(return_dict[worker_id])

    print(f"[Inference] Generated {len(all_results)} predictions")

    # Save results
    with open(pred_file, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print(f"[Inference] Saved to {pred_file}")
    return all_results


def run_evaluation(args, pred_file):
    """Run evaluation based on dataset type."""
    print(f"\n[Evaluation] Starting for {args.dataset}")

    if args.dataset == 'bird':
        from utils.eval.evaluation_bird import main as eval_bird_main
        sys.argv = [
            'evaluation_bird.py',
            '--pred', pred_file,
            '--gold', args.input_file,
            '--db_path', args.db_path,
            '--save_dir', args.output,
            '--mode', 'all_metrics',
            '--sampling_num', str(args.n),
        ]
        eval_bird_main()

    elif args.dataset in ['spider-dev', 'spider-test']:
        from utils.eval.evaluation_spider import run_spider_eval
        run_spider_eval(
            gold_file=args.gold_file,
            pred_file=pred_file,
            db_path=args.db_path,
            table=args.table_file,
            mode='all_metrics',
            save_pred_sqls=False,
            save_dir=args.output,
            sampling_num=args.n,
            k=args.n,
            limit=args.limit if args.limit > 0 else None
        )

    print(f"[Evaluation] Complete")


def get_dataset_config(dataset):
    """Get dataset-specific paths."""
    configs = {
        'bird': {
            'input_file': 'data/BIRD/dev.json',
            'db_path': 'data/BIRD/database',
            'table_value_cache': 'data/BIRD/bird_db_id2sampled_db_values.json',
            'table_info_cache': 'data/BIRD/bird_db_id2db_info.json',
            'gold_file': None,
            'table_file': None,
        },
        'spider-dev': {
            'input_file': 'data/Spider/dev.json',
            'db_path': 'data/Spider/test_database',
            'table_value_cache': 'data/Spider/spiderdev_db_id2sampled_db_values.json',
            'table_info_cache': 'data/Spider/spiderdev_db_id2db_info.json',
            'gold_file': 'data/Spider/dev_gold.sql',
            'table_file': 'data/Spider/tables.json',
        },
        'spider-test': {
            'input_file': 'data/Spider/test.json',
            'db_path': 'data/Spider/test_database',
            'table_value_cache': 'data/Spider/spidertest_db_id2sampled_db_values.json',
            'table_info_cache': 'data/Spider/spidertest_db_id2db_info.json',
            'gold_file': 'data/Spider/test_gold.sql',
            'table_file': 'data/Spider/test_tables.json',
        },
    }
    return configs.get(dataset, configs['bird'])


def main():
    parser = argparse.ArgumentParser(description='Single-Turn Text2SQL Pipeline')

    # Required
    parser.add_argument('--model', type=str, required=True, help='Model path')
    parser.add_argument('--dataset', type=str, required=True,
                        choices=['bird', 'spider-dev', 'spider-test'])
    parser.add_argument('--output', type=str, required=True, help='Output directory')

    # GPU settings
    parser.add_argument('--gpu_ids', type=str, default='0,1', help='Comma-separated GPU IDs')

    # Inference settings
    parser.add_argument('--n', type=int, default=16, help='Number of candidates')
    parser.add_argument('--temperature', type=float, default=0.8, help='Sampling temperature')
    parser.add_argument('--limit', type=int, default=0, help='Limit samples (0=all)')
    parser.add_argument('--think_mode', action='store_true', help='Enable thinking mode')

    # Optional overrides
    parser.add_argument('--input_file', type=str, default=None)
    parser.add_argument('--db_path', type=str, default=None)
    parser.add_argument('--table_value_cache', type=str, default=None)
    parser.add_argument('--table_info_cache', type=str, default=None)
    parser.add_argument('--gold_file', type=str, default=None)
    parser.add_argument('--table_file', type=str, default=None)

    # Control
    parser.add_argument('--skip_inference', action='store_true', help='Skip inference if pred exists')
    parser.add_argument('--inference_only', action='store_true', help='Only run inference')
    parser.add_argument('--eval_only', action='store_true', help='Only run evaluation')

    # Debug
    parser.add_argument('--debug', action='store_true', help='Save full LLM prompts for debugging')

    args = parser.parse_args()

    # Get dataset config and apply defaults
    config = get_dataset_config(args.dataset)
    for key, value in config.items():
        if getattr(args, key, None) is None:
            setattr(args, key, value)

    # Create output directory
    os.makedirs(args.output, exist_ok=True)

    pred_file = os.path.join(args.output, 'generated_sql.json')

    print("=" * 60)
    print("Single-Turn Text2SQL Pipeline")
    print("=" * 60)
    print(f"Model:   {args.model}")
    print(f"Dataset: {args.dataset}")
    print(f"Output:  {args.output}")
    print(f"GPUs:    {args.gpu_ids}")
    print(f"N:       {args.n}")
    print("=" * 60)

    # Phase 1: Inference
    if not args.eval_only:
        if os.path.exists(pred_file) and args.skip_inference:
            print(f"\n[Inference] SKIPPED - {pred_file} exists")
        else:
            run_inference(args, pred_file)

    # Phase 2: Evaluation
    if not args.inference_only:
        if not os.path.exists(pred_file):
            print(f"\n[Evaluation] SKIPPED - {pred_file} not found")
        else:
            run_evaluation(args, pred_file)

    print("\n" + "=" * 60)
    print("COMPLETED")
    print("=" * 60)


if __name__ == '__main__':
    # Set multiprocessing start method
    import multiprocessing
    try:
        multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass

    main()
