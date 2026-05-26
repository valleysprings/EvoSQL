import re
import os
from typing import Dict, Tuple, Optional
import json
from datetime import datetime
import threading

try:
    from func_timeout import func_timeout, FunctionTimedOut
except ImportError:  # pragma: no cover - dependency may be absent in lightweight envs
    FunctionTimedOut = TimeoutError

    def func_timeout(timeout: float, func, args=(), kwargs=None):
        del timeout
        if kwargs is None:
            kwargs = {}
        return func(*args, **kwargs)

from utils.eval.sql_execution import eval_exec_match

# Detailed reward logging is opt-in. Training summaries are emitted by VERL's
# file logger, so avoid creating legacy reward-detail directories on import.
REWARD_LOG_DIR = os.environ.get('REWARD_LOG_DIR')
if REWARD_LOG_DIR:
    os.makedirs(REWARD_LOG_DIR, exist_ok=True)

SQLR1_REWARD_TIMEOUT_SECONDS = float(os.environ.get('SQLR1_REWARD_TIMEOUT_SECONDS', '30'))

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
    if not log_dir:
        return
    os.makedirs(log_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"reward_log_{timestamp}.jsonl")

    with open(log_file, 'a', encoding='utf-8') as f:
        f.write(json.dumps(data, ensure_ascii=False) + '\n')


def extract_solution(solution_str: str) -> Tuple[Optional[str], str, str]:
    """Extracts the final answer from the model's response string."""
    if "Assistant:" in solution_str:
        processed_str = solution_str.split("Assistant:", 1)[1]
    elif "<|im_start|>assistant" in solution_str:
        processed_str = solution_str.split("<|im_start|>assistant", 1)[1]
    else:
        processed_str = solution_str

    has_think_tags = '<think>' in processed_str and '</think>' in processed_str
    has_answer_tags = '<answer>' in processed_str and '</answer>' in processed_str

    if has_think_tags or has_answer_tags:
        answer_pattern = r'<answer>(.*?)</answer>'
        matches = list(re.finditer(answer_pattern, processed_str, re.DOTALL))
        think_pattern = r'<think>(.*?)</think>'
        think_matches = list(re.finditer(think_pattern, processed_str, re.DOTALL))

        final_think = think_matches[-1].group(1).strip() if think_matches else None

        if not matches:
            return None, final_think, processed_str

        final_answer = matches[-1].group(1).strip()
        return final_answer, final_think, processed_str
    else:
        sql_pattern = r'```(?:sql)?\s*(.*?)\s*```'
        sql_matches = list(re.finditer(sql_pattern, processed_str, re.DOTALL))

        if not sql_matches:
            return None, None, processed_str

        sql_code = sql_matches[-1].group(1).strip()
        final_answer = f"```sql\n{sql_code}\n```"
        first_sql_pos = sql_matches[0].start()
        final_think = processed_str[:first_sql_pos].strip() if first_sql_pos > 0 else processed_str

        return final_answer, final_think, processed_str


def parse_sql_from_answer(answer_text: str) -> Optional[str]:
    """Parses SQL from the model's answer text."""
    sql_pattern = r'```sql(.*?)```'
    matches = list(re.finditer(sql_pattern, answer_text, re.DOTALL))

    if not matches:
        return None

    return matches[-1].group(1).strip()


def validate_response_structure(answer_str: str, processed_str: str):
    """Validate response structure and extract SQL."""
    has_think_tags = '<think>' in processed_str and '</think>' in processed_str
    has_answer_tags = '<answer>' in processed_str and '</answer>' in processed_str

    if has_think_tags or has_answer_tags:
        validation_passed = True
        tags = {
            'answer_start': ('<answer>', 1),
            'answer_end': ('</answer>', 1),
        }
        if has_think_tags:
            tags.update({
                'think_start': ('<think>', 1),
                'think_end': ('</think>', 1),
            })

        positions = {}
        for tag_name, (tag_str, expected_count) in tags.items():
            count = processed_str.count(tag_str)
            positions[tag_name] = pos = processed_str.find(tag_str)
            if count != expected_count:
                validation_passed = False

        if positions['answer_start'] > positions['answer_end']:
            validation_passed = False
        if has_think_tags and (
            positions['think_start'] > positions['think_end'] or
            positions['think_end'] > positions['answer_start']
        ):
            validation_passed = False

        if validation_passed and answer_str:
            pred_sql = parse_sql_from_answer(answer_str)
            if not pred_sql:
                validation_passed = False
        else:
            pred_sql = None

        return pred_sql, validation_passed
    else:
        if answer_str is None:
            return None, False

        pred_sql = parse_sql_from_answer(answer_str)
        validation_passed = pred_sql is not None
        return pred_sql, validation_passed


def compute_score(data_source: str = None,
                 solution_str: str = None,
                 ground_truth: Dict[str, str] = None,
                 extra_info: Dict = None,
                 format_reward: int = 1,
                 **kwargs):
    """Computes comprehensive score for model response."""
    del data_source, format_reward, kwargs
    extra_info = extra_info or {}
    FORMAT_REWARD = 1
    EXEC_REWARD = 2
    RESULT_REWARD = 3

    LIMIT_LENGTH = 2048
    sample_id = get_next_sample_id()
    total_score = 0

    db_name = ground_truth.get('db_id', '').replace('\n', '').strip()
    gold_sql = re.sub(r'\s+', ' ', ground_truth.get('sql', ''))
    answer_text, think_text, processed_str = extract_solution(solution_str)
    pred_sql, format_correct = validate_response_structure(answer_text, processed_str)
    format_score = FORMAT_REWARD if format_correct else -abs(FORMAT_REWARD)

    exec_score = 0
    result_score = 0
    exec_status = None

    if format_correct and pred_sql:
        db_path = str(extra_info.get('db_path', '') or '').strip()
        if not db_path:
            db_path = os.path.join('data/SynSQL-2.5M/databases', db_name, db_name + '.sqlite')
        pred_sql = re.sub(r'\s+', ' ', pred_sql)

        try:
            exec_status = func_timeout(
                timeout=SQLR1_REWARD_TIMEOUT_SECONDS,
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
        except Exception:
            exec_status = 'Unexecutable'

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

    length_score = 0
    if format_correct and exec_status == 'Match' and think_text and answer_text and pred_sql:
        pos_length = len(think_text) + len(answer_text)
        if pos_length <= LIMIT_LENGTH:
            sql_in_answer_sub_score = len(pred_sql) / len(answer_text)
            length_sub_score = pos_length / LIMIT_LENGTH * 0.5
            length_score = length_sub_score + sql_in_answer_sub_score
        else:
            sql_in_answer_sub_score = len(pred_sql) / len(answer_text)
            length_score = 0.5 + sql_in_answer_sub_score

    total_score = format_score + exec_score + result_score + length_score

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
    }

    try:
        log_reward_details(log_data)
    except Exception:
        pass

    return total_score
