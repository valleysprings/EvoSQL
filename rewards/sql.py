import re
import os
import sys
from typing import Dict, Tuple, Optional
from func_timeout import func_timeout, FunctionTimedOut
import json
from datetime import datetime
import threading

# Add rewards directory to Python path for imports
_current_dir = os.path.dirname(os.path.abspath(__file__))
if _current_dir not in sys.path:
    sys.path.insert(0, _current_dir)

from exec_eval import eval_exec_match
import signal

# Setup detailed reward logging
REWARD_LOG_DIR = os.environ.get('REWARD_LOG_DIR', 'logs/reward_details')
os.makedirs(REWARD_LOG_DIR, exist_ok=True)

# Global counter for sample tracking
_sample_counter = 0
_counter_lock = threading.Lock()

def get_next_sample_id():
    """Thread-safe sample ID generator."""
    global _sample_counter
    with _counter_lock:
        _sample_counter += 1
        return _sample_counter

def log_reward_details(data: dict, log_dir: str = None):
    """Log detailed reward information to file."""
    if log_dir is None:
        log_dir = REWARD_LOG_DIR

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"reward_log_{timestamp}.jsonl")

    with open(log_file, 'a', encoding='utf-8') as f:
        f.write(json.dumps(data, ensure_ascii=False) + '\n')

def extract_solution(solution_str: str) -> Tuple[Optional[str], str]:
    """Extracts the final answer from the model's response string.

    Supports two formats:
    1. XML format (Qwen-style): <think>...</think><answer>...</answer>
    2. Plain format (OmniSQL-style): plain text with SQL in ```sql ``` code blocks

    Args:
        solution_str: Raw response string from the language model

    Returns:
        Tuple containing (answer_text, think_text, processed_string)
    """
    # The model directly generates content starting with <think>
    # Check if we need to split by assistant markers (for some legacy formats)
    if "Assistant:" in solution_str:
        processed_str = solution_str.split("Assistant:", 1)[1]
    elif "<|im_start|>assistant" in solution_str:
        processed_str = solution_str.split("<|im_start|>assistant", 1)[1]
    else:
        # Modern format: solution_str is already the generated content
        processed_str = solution_str

    # Check if response has XML tags (Qwen format)
    has_think_tags = '<think>' in processed_str and '</think>' in processed_str
    has_answer_tags = '<answer>' in processed_str and '</answer>' in processed_str

    if has_think_tags or has_answer_tags:
        # XML format: Extract using XML-style tags
        answer_pattern = r'<answer>(.*?)</answer>'
        matches = list(re.finditer(answer_pattern, processed_str, re.DOTALL))
        think_pattern = r'<think>(.*?)</think>'
        think_matches = list(re.finditer(think_pattern, processed_str, re.DOTALL))

        if not think_matches:
            # print("[Error] No valid think tags found")
            final_think = None
        else:
            final_think = think_matches[-1].group(1).strip()

        if not matches:
            # print("[Error] No valid answer tags found")
            return None, final_think, processed_str

        final_answer = matches[-1].group(1).strip()
        return final_answer, final_think, processed_str
    else:
        # Plain format (OmniSQL-style): Extract SQL from code blocks
        # The entire response is the "thinking" part
        # The SQL query in code blocks is the "answer" part
        sql_pattern = r'```(?:sql)?\s*(.*?)\s*```'
        sql_matches = list(re.finditer(sql_pattern, processed_str, re.DOTALL))

        if not sql_matches:
            # No SQL code block found
            return None, None, processed_str

        # Use the last SQL code block as the answer
        sql_code = sql_matches[-1].group(1).strip()

        # Wrap SQL in answer format for compatibility with downstream processing
        final_answer = f"```sql\n{sql_code}\n```"

        # Use the text before the first SQL code block as thinking
        first_sql_pos = sql_matches[0].start()
        final_think = processed_str[:first_sql_pos].strip() if first_sql_pos > 0 else processed_str

        return final_answer, final_think, processed_str

def parse_sql_from_answer(answer_text: str) -> Optional[str]:
    """Parses SQL from the model's answer text.

    Args:
        answer_text: Text extracted from model's <answer> tags

    Returns:
        SQL string, or None if no SQL is found
    """
    sql_pattern = r'```sql(.*?)```'
    matches = list(re.finditer(sql_pattern, answer_text, re.DOTALL))

    if not matches:
        # print("[Error] No valid SQL tags found")
        return None

    # print(f"[Parsed SQL]: {matches[-1].group(1).strip()}")
    return matches[-1].group(1).strip()

def validate_response_structure(answer_str: str, processed_str: str) -> bool:
    """Performs comprehensive validation of response structure.

    Supports two formats:
    1. XML format (Qwen-style): Validates <think> and <answer> tags
    2. Plain format (OmniSQL-style): Only validates SQL code block presence

    Args:
        answer_str: Extracted answer string (or None if extraction failed)
        processed_str: Processed response string from the model

    Returns:
        Tuple of (pred_sql, validation_passed)
    """
    # print("\n[Structure Validation]")

    # Check if this is XML format or plain format
    has_think_tags = '<think>' in processed_str and '</think>' in processed_str
    has_answer_tags = '<answer>' in processed_str and '</answer>' in processed_str

    if has_think_tags or has_answer_tags:
        # XML format validation
        validation_passed = True

        # Check required tags
        tags = {
            'think_start': ('<think>', 1),
            'think_end': ('</think>', 1),
            'answer_start': ('<answer>', 1),
            'answer_end': ('</answer>', 1)
        }

        positions = {}
        for tag_name, (tag_str, expected_count) in tags.items():
            count = processed_str.count(tag_str)
            positions[tag_name] = pos = processed_str.find(tag_str)

            # print(f"  {tag_str}: count={count}, position={pos}")

            if count != expected_count:
                # print(f"  [Error] {tag_str} appears {count} times (expected {expected_count})")
                validation_passed = False

        # Verify tag order
        if (positions['think_start'] > positions['think_end'] or
            positions['think_end'] > positions['answer_start'] or
            positions['answer_start'] > positions['answer_end']):
            # print("  [Error] Incorrect tag order: Expected <think>...</think><answer>...</answer>")
            validation_passed = False
        # else:
            # print("Tag sequence validation passed")

        # Extract SQL from answer text
        if validation_passed and answer_str:
            pred_sql = parse_sql_from_answer(answer_str)
            if not pred_sql:
                validation_passed = False
        else:
            pred_sql = None

        return pred_sql, validation_passed
    else:
        # Plain format validation (OmniSQL-style)
        # Just check if we have SQL code and answer_str is not None
        if answer_str is None:
            return None, False

        # Extract SQL from answer text
        pred_sql = parse_sql_from_answer(answer_str)
        validation_passed = pred_sql is not None

        return pred_sql, validation_passed

def compute_score(data_source: str = None,
                 solution_str: str = None,
                 ground_truth: Dict[str, str] = None,
                 extra_info: Dict = None,
                 format_reward: int = 1,
                 **kwargs) :
    """Computes comprehensive score for model response.

    Compatible with both naive and prime reward managers:
    - naive: calls with keyword arguments
    - prime: calls with positional arguments (data_source, solution_str, ground_truth, extra_info)

    Args:
        data_source: Data source identifier (e.g., "gsm8k", "math")
        solution_str: Raw model response string
        ground_truth: Dictionary containing ground truth data
        extra_info: Additional information dictionary
        format_reward: Points awarded/deducted for format correctness
    Returns:
        Total score (sum of format and answer rewards)
    """
    FORMAT_REWARD = 1
    EXEC_REWARD = 2
    RESULT_REWARD = 3

    LIMIT_LENGTH = 2048

    # Get sample ID for tracking
    sample_id = get_next_sample_id()

    total_score = 0

    # Parse ground truth data
    db_name = ground_truth.get('db_id', '').replace('\n', '').strip()
    gold_sql = re.sub(r'\s+', ' ', ground_truth.get('sql', ''))
    # Extract model answer
    answer_text, think_text, processed_str = extract_solution(solution_str)

    # Format Reward
    pred_sql, format_correct = validate_response_structure(answer_text, processed_str)
    format_score = FORMAT_REWARD if format_correct else -abs(FORMAT_REWARD)

    exec_score = 0
    result_score = 0
    exec_status = None

    if format_correct and pred_sql:
        # Validate Exec Score
        db_path = os.path.join('data/NL2SQL/SynSQL-2.5M/databases', db_name, db_name + '.sqlite')
        pred_sql = re.sub(r'\s+', ' ', pred_sql)
        # print(f"[DB NAME]: {db_name}")
        # print(f"[DB PATH]: {db_path}")
        # print(f"[Gold SQL]: {gold_sql}")
        # print(f"[Pred SQL]: {pred_sql}")

        try:
            exec_status = func_timeout(
                timeout=30,
                func=eval_exec_match,
                args=(db_path, pred_sql, gold_sql),
                kwargs={
                    'plug_value': False,
                    'keep_distinct': False,
                    'progress_bar_for_each_datapoint': False
                }
            )
        except FunctionTimedOut:
            exec_status = 'Unexecutable'
        except Exception as e:
            # print(f"[Error] SQL execution failed: {e}")
            exec_status = 'Unexecutable'

        # print(f"[Exec status]: {exec_status}")

        if exec_status == 'Unexecutable':
            exec_score = -abs(EXEC_REWARD)
            result_score = 0
        elif exec_status == 'Gold Error':
            exec_score = 0
            result_score = 0
        elif exec_status == 'Mismatch':
            exec_score = EXEC_REWARD
            result_score = -abs(RESULT_REWARD)
        elif exec_status == 'Match':
            exec_score = EXEC_REWARD
            result_score = RESULT_REWARD

    # Length Reward v1: 鼓励输出接近 LIMIT_LENGTH，同时增加 SQL 在 answer 中的比例，但是要在 SQL 可执行才有意义
    # Length Reward v2: 更严格的长度奖励，只有 match 才有分，且比例更小 1 分
    # if format_correct and (exec_status == 'Mismatch' or exec_status == 'Match'):
    length_score = 0
    if format_correct and exec_status == 'Match' and think_text and answer_text and pred_sql:
        pos_length = len(think_text) + len(answer_text)
        if pos_length <= LIMIT_LENGTH:
            sql_in_answer_sub_score = len(pred_sql) / len(answer_text)
            length_sub_score = pos_length / LIMIT_LENGTH * 0.5
            length_score = length_sub_score + sql_in_answer_sub_score
            # print(f"[Length pos_length]: {pos_length}")
            # print(f"[Length pred_sql]: {len(pred_sql)}")
            # print(f"[Length answer_text]: {len(answer_text)}")
        else:
            sql_in_answer_sub_score = len(pred_sql) / len(answer_text)
            length_score = 0.5 + sql_in_answer_sub_score



    total_score = format_score + exec_score + result_score + length_score

    # Log detailed reward information
    log_data = {
        'sample_id': sample_id,
        'timestamp': datetime.now().isoformat(),
        'db_name': db_name,
        'gold_sql': gold_sql,
        'generated_response': solution_str[:500] + '...' if len(solution_str) > 500 else solution_str,
        'processed_str': processed_str[:500] + '...' if len(processed_str) > 500 else processed_str,
        'think_text': think_text[:200] + '...' if think_text and len(think_text) > 200 else think_text,
        'answer_text': answer_text[:200] + '...' if answer_text and len(answer_text) > 200 else answer_text,
        'pred_sql': pred_sql,
        'format_correct': format_correct,
        'exec_status': exec_status,
        'scores': {
            'format_score': format_score,
            'exec_score': exec_score,
            'result_score': result_score,
            'length_score': length_score,
            'total_score': total_score
        },
        'lengths': {
            'think_length': len(think_text) if think_text else 0,
            'answer_length': len(answer_text) if answer_text else 0,
            'pred_sql_length': len(pred_sql) if pred_sql else 0
        }
    }

    try:
        log_reward_details(log_data)
    except Exception as e:
        # Don't fail the reward computation if logging fails
        print(f"[Warning] Failed to log reward details: {e}")

    return total_score
