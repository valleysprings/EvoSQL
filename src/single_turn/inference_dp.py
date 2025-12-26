import multiprocessing
# CRITICAL: Set multiprocessing start method BEFORE any CUDA-related imports
# This must be done at module level, not inside if __name__ == '__main__'
multiprocessing.set_start_method('spawn', force=True)

import argparse
import json
import re
import os
from typing import List, Dict
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

from utils.preprocess.input_seq import get_input_seq
from utils.logger import VLLMDebugLogger
from multi_turn.prompt import build_elicit_prompt


def parse_response(response):
    """
    Extract SQL query from model response.

    Primary: SQL code block (```sql ... ```)
    Only use fallback when primary extraction fails completely.
    """
    if not response:
        return ""

    # Primary: SQL code block
    pattern = r"```sql\s*(.*?)\s*```"
    matches = re.findall(pattern, response, re.DOTALL | re.IGNORECASE)
    if matches:
        return matches[-1].strip()

    # Also try generic code block with SELECT
    pattern = r"```\s*(SELECT\s+.*?)\s*```"
    matches = re.findall(pattern, response, re.DOTALL | re.IGNORECASE)
    if matches:
        return matches[-1].strip()

    # Return empty - fallback will be applied at batch level if ALL are empty
    return ""


def parse_response_fallback(response):
    """
    Fallback SQL extraction - only used when primary extraction fails for ALL candidates.
    """
    if not response:
        return ""

    # Try answer tags
    pattern = r"<answer>\s*(.*?)\s*</answer>"
    matches = re.findall(pattern, response, re.DOTALL | re.IGNORECASE)
    if matches:
        sql = matches[-1].strip()
        sql = re.sub(r"```sql\s*", "", sql, flags=re.IGNORECASE)
        sql = re.sub(r"\s*```", "", sql)
        if re.search(r'\bSELECT\b.*\bFROM\b', sql, re.IGNORECASE | re.DOTALL):
            return sql.strip()

    # Raw SELECT statement
    pattern = r"(SELECT\s+(?:DISTINCT\s+)?(?:\*|[\w\s,`'\"\[\]().*]+)\s+FROM\s+.+?)(?:;|$)"
    matches = re.findall(pattern, response, re.DOTALL | re.IGNORECASE)
    if matches:
        sql = matches[-1].strip()
        if not re.search(r'^\d+\.\s', sql, re.MULTILINE) and not re.search(r'^-\s', sql, re.MULTILINE):
            return sql

    # Last resort
    pattern = r"(SELECT\s+.+?\s+FROM\s+.+?)(?:;|$)"
    matches = re.findall(pattern, response, re.DOTALL | re.IGNORECASE)
    if matches:
        sql = matches[-1].strip()
        if not re.search(r'^\d+\.\s', sql, re.MULTILINE) and not re.search(r'^-\s', sql, re.MULTILINE):
            return sql

    return ""


def worker_process(gpu_id: int, data_chunk: List[Dict], opt, return_dict: Dict, worker_id: int):
    """
    Worker process for data parallel inference
    Each worker runs on a single GPU and processes a subset of data
    """
    # Set GPU for this worker
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)

    print(f"[Worker {worker_id}] Starting on GPU {gpu_id}, processing {len(data_chunk)} samples")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(opt.nl2sql_ckpt_path, trust_remote_code=True, local_files_only=True)

    # Determine stop tokens
    if "Qwen2.5-" in opt.nl2sql_ckpt_path:
        stop_token_ids = [151645]
    elif "deepseek-coder-" in opt.nl2sql_ckpt_path:
        stop_token_ids = [32021]
    elif "DeepSeek-Coder-V2" in opt.nl2sql_ckpt_path:
        stop_token_ids = [100001]
    elif "OpenCoder-" in opt.nl2sql_ckpt_path:
        stop_token_ids = [96539]
    elif "Meta-Llama-" in opt.nl2sql_ckpt_path:
        stop_token_ids = [128009, 128001]
    elif "granite-" in opt.nl2sql_ckpt_path:
        stop_token_ids = [0]
    elif "starcoder2-" in opt.nl2sql_ckpt_path:
        stop_token_ids = [0]
    elif "Codestral-" in opt.nl2sql_ckpt_path:
        stop_token_ids = [2]
    elif "Mixtral-" in opt.nl2sql_ckpt_path:
        stop_token_ids = [2]
    elif "OmniSQL-" in opt.nl2sql_ckpt_path:
        stop_token_ids = [151645]
    else:
        stop_token_ids = [151645]

    max_model_len = 8192
    max_output_len = 2048

    # Create sampling params
    if "Qwen3-" in opt.nl2sql_ckpt_path:
        sampling_params = SamplingParams(
            temperature = opt.temperature,
            max_tokens = max_output_len,
            n = opt.n,
            top_p=0.8,
            top_k=20,
        )
    else:
        sampling_params = SamplingParams(
            temperature = opt.temperature,
            max_tokens = max_output_len,
            n = opt.n,
            stop_token_ids = stop_token_ids
        )

    # Initialize LLM (single GPU per worker)
    llm = LLM(
        model = opt.nl2sql_ckpt_path,
        dtype = "bfloat16",
        tensor_parallel_size = 1,  # Each worker uses only 1 GPU
        max_model_len = max_model_len,
        gpu_memory_utilization = 0.60,
        swap_space = 42,
        enforce_eager = True,
        disable_custom_all_reduce = True,
        trust_remote_code = True
    )

    # Prepare prompts - use build_elicit_prompt to wrap get_input_seq output
    # This ensures single-turn uses the same prompt format as multi-turn
    if "Qwen3-" in opt.nl2sql_ckpt_path:
        chat_prompts = [tokenizer.apply_chat_template(
            [{"role": "user", "content": build_elicit_prompt(get_input_seq(
                data, opt.database_path, opt.dataset_name, opt.table_value_cache_path, opt.table_info_cache_path
                ))}],
            add_generation_prompt = True, tokenize = False
        ) for data in data_chunk]
    else:
        chat_prompts = [tokenizer.apply_chat_template(
            [{"role": "user", "content": build_elicit_prompt(get_input_seq(
                data, opt.database_path, opt.dataset_name, opt.table_value_cache_path, opt.table_info_cache_path
                ))}],
            add_generation_prompt = True, tokenize = False, enable_thinking=opt.think_mode
        ) for data in data_chunk]

    # Generate
    print(f"[Worker {worker_id}] Generating responses...")
    outputs = llm.generate(chat_prompts, sampling_params)

    # Debug logging (if enabled)
    debug_enabled = getattr(opt, 'debug', False)
    debug_log_dir = getattr(opt, 'debug_log_dir', None)
    if debug_enabled and debug_log_dir:
        vllm_logger = VLLMDebugLogger(debug_log_dir, enabled=True)
        all_responses = [[o.text for o in output.outputs] for output in outputs]
        vllm_logger.log_call(
            phase="inference",
            prompts=chat_prompts,
            responses=all_responses,
            sampling_params={'temperature': opt.temperature, 'n': opt.n},
            iteration=0
        )
        vllm_logger.log_summary()

    # Process results
    results = []
    for data, output, prompt in zip(data_chunk, outputs, chat_prompts):
        responses = [o.text for o in output.outputs]

        # Primary extraction: ```sql``` blocks
        sqls = [parse_response(response) for response in responses]

        # Fallback: only if ALL primary extractions failed
        if all(not sql for sql in sqls):
            sqls = [parse_response_fallback(response) for response in responses]

        data["responses"] = responses
        data["pred_sqls"] = sqls
        if debug_enabled:
            data["full_prompt"] = prompt  # Save full prompt for debugging
        results.append(data)

    print(f"[Worker {worker_id}] Finished processing {len(results)} samples")
    return_dict[worker_id] = results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--nl2sql_ckpt_path", type = str)
    parser.add_argument("--dataset_name", type = str, help = "the name of the dataset")
    parser.add_argument("--input_file", type = str, help = "the input file path (prompts)")
    parser.add_argument("--output_file", type = str, help = "the output file path (results)")
    parser.add_argument("--database_path", type = str, help = "the path of the database")
    parser.add_argument("--num_gpus", type = int, help = "the number of GPUs for data parallel", default = 4)
    parser.add_argument("--gpu_ids", type = str, help = "comma-separated GPU IDs (e.g., '0,1,2,3')", default = None)
    parser.add_argument("--n", type = int, help = "the number of generated responses", default = 4)
    parser.add_argument("--temperature", type = float, help = "temperature of llm's sampling", default = 1.0)
    parser.add_argument("--output_format", type = str, help = "the format of the output file", default = "json")
    parser.add_argument("--table_value_cache_path", type = str)
    parser.add_argument("--table_info_cache_path", type = str)
    parser.add_argument("--think_mode", type = bool, default=False)
    parser.add_argument("--limit", type = int, default = 0, help = "limit the number of samples to process (0 = all)")

    opt = parser.parse_args()
    print(opt)

    # Parse GPU IDs
    if opt.gpu_ids:
        gpu_ids = [int(x) for x in opt.gpu_ids.split(',')]
        opt.num_gpus = len(gpu_ids)
    else:
        gpu_ids = list(range(opt.num_gpus))

    print(f"Using {opt.num_gpus} GPUs: {gpu_ids}")

    # Load dataset
    input_dataset = json.load(open(opt.input_file))

    # Apply limit if specified
    if opt.limit > 0:
        input_dataset = input_dataset[:opt.limit]
        print(f"Limited to first {opt.limit} samples (actual: {len(input_dataset)})")

    total_samples = len(input_dataset)
    print(f"Total samples: {total_samples}")

    # Split data into chunks for each GPU
    chunk_size = (total_samples + opt.num_gpus - 1) // opt.num_gpus
    data_chunks = [input_dataset[i:i+chunk_size] for i in range(0, total_samples, chunk_size)]

    print(f"Split data into {len(data_chunks)} chunks, each with ~{chunk_size} samples")

    # Create shared dict for results
    manager = multiprocessing.Manager()
    return_dict = manager.dict()

    # Start worker processes
    processes = []
    for worker_id, (gpu_id, data_chunk) in enumerate(zip(gpu_ids, data_chunks)):
        p = multiprocessing.Process(
            target=worker_process,
            args=(gpu_id, data_chunk, opt, return_dict, worker_id)
        )
        p.start()
        processes.append(p)

    # Wait for all workers to finish
    for p in processes:
        p.join()

    # Merge results from all workers
    print("Merging results from all workers...")
    all_results = []
    for worker_id in range(len(data_chunks)):
        all_results.extend(return_dict[worker_id])

    print(f"Total results: {len(all_results)}")

    # Save results
    if opt.output_format == "json":
        with open(opt.output_file, "w", encoding = "utf-8") as f:
            f.write(json.dumps(all_results, indent = 2, ensure_ascii = False))
    elif opt.output_format == "txt":
        txt_results = []
        for data in all_results:
            sqls = data["pred_sqls"]
            if opt.n == 1:
                txt_results.append(sqls[0].replace('\n', ' ').strip() if len(sqls[0]) > 0 else 'SELECT')
            else:
                for i in range(len(sqls)):
                    sqls[i] = sqls[i].replace('\n', ' ').strip() if len(sqls[i]) > 0 else 'SELECT'
                txt_results.append(sqls)
        with open(opt.output_file, "w", encoding = "utf-8") as f:
            f.write("\n".join(txt_results))
    else:
        raise ValueError(f"Invalid output format: {opt.output_format}")

    print(f"✅ Results saved to {opt.output_file}")
