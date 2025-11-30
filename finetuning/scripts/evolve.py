"""
Co-Evolution GRPO Training

架构：
- Base model (qwen3-4b) 只 load 一次，Detector 和 Repairer 共享
- Detector 和 Repairer 各自有独立的 LoRA adapter
- 训练时只更新 LoRA，不 merge
- 存储开销小：每轮只保存 LoRA adapter (~50MB vs ~8GB)

┌─────────────────────────────────────────────────────────────────────┐
│                     Co-Evolution Pipeline                            │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  Base Model (qwen3-4b) ─────────────────────────────────────────┐   │
│       │                                                          │   │
│       ▼                                                          ▼   │
│  ┌──────────────┐                                    ┌─────────────┐ │
│  │ Detector LoRA│                                    │Repairer LoRA│ │
│  └──────────────┘                                    └─────────────┘ │
│       │                                                    │         │
│       ▼                                                    ▼         │
│  检测 SQL 错误 ───────► 只处理错误样本 ───────► 修复 SQL           │
│       │                                                    │         │
│       ▼                                                    ▼         │
│  执行验证得到 reward                               执行验证得到 reward│
│       │                                                    │         │
│       ▼                                                    ▼         │
│  GRPO 更新 LoRA                                   GRPO 更新 LoRA     │
│                                                                      │
│  Detector Reward:                 Repairer Reward:                   │
│    - 正确检测 = +1                  - execute(修复) == execute(gold) = +1│
│    - 误报/漏报 = 0                  - SQL 正确但结果错 = +0.1          │
│                                     - SQL 执行失败 = 0                │
└─────────────────────────────────────────────────────────────────────┘

Usage:
    # Step 1: 训练初始 SFT LoRA adapters (warm start)
    python finetuning/scripts/train.py --task detector --method sft
    python finetuning/scripts/train.py --task repairer --method sft

    # Step 2: Co-evolution GRPO (输入是 SFT 训练的 LoRA adapter 路径)
    python finetuning/scripts/evolution_train.py \\
        --detector-path checkpoints/qwen3-4b/sft/detector_v1 \\
        --repairer-path checkpoints/qwen3-4b/sft/repairer_v1 \\
        --data-path finetuning/data/qwen3-4b/evolution_data.jsonl \\
        --db-root data/spider/database \\
        --num-rounds 3 \\
        --output-dir checkpoints/evolution
"""

import os
import sys
import json
import argparse
import sqlite3
import hashlib
import re
from pathlib import Path
from typing import Dict, List, Any, Tuple
from dataclasses import dataclass
from datetime import datetime
import torch

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))


# =============================================================================
# LoRA Utilities
# =============================================================================

def is_lora_adapter(model_path: str) -> bool:
    """Check if the path is a LoRA adapter (not a full model)."""
    adapter_config = Path(model_path) / "adapter_config.json"
    return adapter_config.exists()


# =============================================================================
# SQL Execution Utilities
# =============================================================================

def execute_sql(sql: str, db_path: str, timeout: float = 30.0) -> Tuple[bool, str]:
    """Execute SQL and return (success, result_hash)."""
    try:
        conn = sqlite3.connect(db_path, timeout=timeout)
        conn.execute("PRAGMA busy_timeout = 30000")
        cursor = conn.cursor()
        cursor.execute(sql)
        result = cursor.fetchall()
        conn.close()

        if result:
            sorted_result = sorted([tuple(r) for r in result])
            result_hash = hashlib.md5(str(sorted_result).encode()).hexdigest()[:16]
        else:
            result_hash = "EMPTY"
        return True, result_hash
    except Exception as e:
        return False, str(e)[:100]


def parse_sql_from_response(response: str) -> str:
    """Extract SQL from model response."""
    # Try ```sql blocks
    pattern = r"```sql\s*(.*?)\s*```"
    matches = re.findall(pattern, response, re.DOTALL | re.IGNORECASE)
    if matches:
        return matches[-1].strip()

    # Try ``` blocks
    pattern = r"```\s*(.*?)\s*```"
    matches = re.findall(pattern, response, re.DOTALL)
    if matches:
        return matches[-1].strip()

    # Try SELECT statement
    match = re.search(r'(SELECT\s+.*?)(?:;|\Z)', response, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()

    return response.strip()


def parse_detection_from_response(response: str) -> Tuple[bool, List[str]]:
    """
    Parse detector output.

    Expected format:
    - "CORRECT" or "correct" → (True, [])
    - "ERROR: [type1, type2]" → (False, [type1, type2])
    """
    response_lower = response.lower().strip()

    if "correct" in response_lower and "error" not in response_lower:
        return True, []

    # Extract error types
    errors = []
    error_patterns = [
        r"error[s]?:\s*\[([^\]]+)\]",
        r"error[s]?:\s*(.+)",
        r"incorrect.*?:\s*(.+)",
    ]
    for pattern in error_patterns:
        match = re.search(pattern, response_lower)
        if match:
            error_str = match.group(1)
            errors = [e.strip() for e in error_str.split(",")]
            break

    if not errors and "error" in response_lower:
        errors = ["unknown"]

    return len(errors) == 0, errors


# =============================================================================
# Reward Functions
# =============================================================================

class DetectorRewardFunction:
    """
    Detector 的 reward function.

    Reward:
        +1.0: 正确检测（预测正确=实际正确，或预测错误=实际错误）
        +0.5: 部分正确（检测到错误但类型不完全对）
         0.0: 完全错误（漏报或误报）
    """

    def __init__(self, db_root: str):
        self.db_root = Path(db_root)

    def __call__(
        self,
        responses: List[str],
        prompts: List[str],
        metadata: List[Dict],
    ) -> List[float]:
        rewards = []

        for response, meta in zip(responses, metadata):
            # Parse prediction
            pred_correct, pred_errors = parse_detection_from_response(response)

            # Get ground truth by execution
            sql = meta.get('sql', '')
            gold_sql = meta.get('gold_sql', '')
            db_id = meta.get('db_id', 'unknown')
            db_path = self.db_root / db_id / f"{db_id}.sqlite"

            if db_path.exists() and sql and gold_sql:
                sql_success, sql_hash = execute_sql(sql, str(db_path))
                gold_success, gold_hash = execute_sql(gold_sql, str(db_path))

                # Ground truth: SQL is correct if execution matches gold
                actual_correct = (sql_success and gold_success and sql_hash == gold_hash)
            else:
                # Fallback: use metadata
                actual_correct = meta.get('is_correct', True)

            # Compute reward
            if pred_correct == actual_correct:
                reward = 1.0  # Perfect detection
            elif not pred_correct and not actual_correct:
                # Both say error, might differ on error types
                reward = 0.5
            else:
                reward = 0.0  # Wrong detection

            rewards.append(reward)

        return rewards


class RepairerRewardFunction:
    """
    Repairer 的 reward function.

    Reward:
        +1.0: 修复成功（执行结果匹配 gold）
        +0.1: SQL 语法正确但结果错误
         0.0: SQL 执行失败
    """

    def __init__(self, db_root: str):
        self.db_root = Path(db_root)

    def __call__(
        self,
        responses: List[str],
        prompts: List[str],
        metadata: List[Dict],
    ) -> List[float]:
        rewards = []

        for response, meta in zip(responses, metadata):
            gold_sql = meta.get('gold_sql', '')
            db_id = meta.get('db_id', 'unknown')
            db_path = self.db_root / db_id / f"{db_id}.sqlite"

            repaired_sql = parse_sql_from_response(response)

            if db_path.exists():
                pred_success, pred_hash = execute_sql(repaired_sql, str(db_path))
                gold_success, gold_hash = execute_sql(gold_sql, str(db_path))

                if pred_success and gold_success and pred_hash == gold_hash:
                    reward = 1.0  # Perfect repair
                elif pred_success:
                    reward = 0.1  # Valid SQL but wrong result
                else:
                    reward = 0.0  # Execution failed
            else:
                # Fallback: string comparison
                if repaired_sql.strip().upper() == gold_sql.strip().upper():
                    reward = 1.0
                else:
                    reward = 0.0

            rewards.append(reward)

        return rewards


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class CoEvolutionConfig:
    """Configuration for co-evolution GRPO training."""
    # Model paths
    detector_path: str = None
    repairer_path: str = None
    base_model: str = "/mnt/shared-storage-user/zhoujiawei/simple_pj_SQL/SQL-R2/models/qwen3-4b"

    # Data
    data_path: str = "finetuning/data/qwen3-4b/evolution_data.jsonl"
    db_root: str = "data/spider/database"
    output_dir: str = "checkpoints/evolution"

    # Evolution settings
    num_rounds: int = 3

    # GRPO hyperparameters
    num_samples: int = 4          # G in GRPO
    temperature: float = 0.7
    max_new_tokens: int = 512
    kl_coef: float = 0.05
    clip_ratio: float = 0.2

    # Training per round
    num_epochs_per_round: int = 1
    batch_size: int = 8
    micro_batch_size: int = 2
    learning_rate: float = 5e-6
    max_grad_norm: float = 1.0

    # LoRA
    use_lora: bool = True
    lora_rank: int = 16
    lora_alpha: int = 32

    # Distributed
    num_gpus: int = 8


# =============================================================================
# Co-Evolution Trainer
# =============================================================================

class CoEvolutionTrainer:
    """
    Co-evolution trainer for Detector and Repairer.

    架构：
    - Base model (qwen3-4b) 只加载一次，共享
    - Detector 和 Repairer 各自有独立的 LoRA adapter
    - 训练时只更新 LoRA，不 merge
    - 存储开销小：每轮只保存 LoRA adapter (~50MB vs ~8GB)
    """

    def __init__(self, config: CoEvolutionConfig):
        self.config = config
        self.round_idx = 0

        # Validate adapter paths (required - must start from SFT checkpoints)
        if not config.detector_path or not Path(config.detector_path).exists():
            raise ValueError(f"Detector adapter not found: {config.detector_path}")
        if not config.repairer_path or not Path(config.repairer_path).exists():
            raise ValueError(f"Repairer adapter not found: {config.repairer_path}")

        # LoRA adapter paths
        self.detector_adapter = config.detector_path
        self.repairer_adapter = config.repairer_path

        # Output
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Reward functions
        self.detector_reward_fn = DetectorRewardFunction(db_root=config.db_root)
        self.repairer_reward_fn = RepairerRewardFunction(db_root=config.db_root)

        # Logging
        self.log_file = self.output_dir / "evolution.log"

        # Base model and tokenizer (loaded once, shared)
        self._base_model = None
        self._tokenizer = None

    def log(self, message: str):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_line = f"[{timestamp}] {message}"
        print(log_line)
        with open(self.log_file, 'a') as f:
            f.write(log_line + '\n')

    def _get_base_model(self):
        """Load base model once and share across training."""
        if self._base_model is not None:
            return self._base_model, self._tokenizer

        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.log(f"Loading base model: {self.config.base_model}")
        self._base_model = AutoModelForCausalLM.from_pretrained(
            self.config.base_model,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            device_map="auto",
        )
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.config.base_model,
            trust_remote_code=True,
        )
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self.log("Base model loaded!")
        return self._base_model, self._tokenizer

    def _unload_base_model(self):
        """Unload base model to free GPU memory."""
        if self._base_model is not None:
            del self._base_model
            self._base_model = None
            torch.cuda.empty_cache()
            self.log("Base model unloaded to free memory")

    def run(self):
        """Run co-evolution GRPO training."""
        self.log("=" * 70)
        self.log("Co-Evolution GRPO Training")
        self.log("=" * 70)
        self.log(f"Base Model: {self.config.base_model}")
        self.log(f"Detector Adapter: {self.detector_adapter}")
        self.log(f"Repairer Adapter: {self.repairer_adapter}")
        self.log(f"Data: {self.config.data_path}")
        self.log(f"Rounds: {self.config.num_rounds}")
        self.log(f"GRPO samples (G): {self.config.num_samples}")
        self.log("=" * 70)

        # Load data
        data = self._load_data(self.config.data_path)
        self.log(f"Loaded {len(data)} samples")

        for round_idx in range(self.config.num_rounds):
            self.round_idx = round_idx
            round_dir = self.output_dir / f"round_{round_idx + 1}"
            round_dir.mkdir(parents=True, exist_ok=True)

            self.log(f"\n{'=' * 70}")
            self.log(f"ROUND {round_idx + 1}/{self.config.num_rounds}")
            self.log(f"{'=' * 70}")

            # Step 1: GRPO for Detector
            self.log("\n--- Step 1: Detector GRPO ---")
            detector_data = self._prepare_detector_data(data)
            new_detector_adapter = self._train_grpo(
                task="detector",
                adapter_path=self.detector_adapter,
                data=detector_data,
                reward_fn=self.detector_reward_fn,
                output_dir=round_dir / "detector",
            )
            self.detector_adapter = new_detector_adapter

            # Step 2: Run detector to get error samples for repairer
            self.log("\n--- Step 2: Running Detector Inference ---")
            error_samples = self._run_detector_inference(data)
            self.log(f"Found {len(error_samples)} error samples for repairer")

            # Step 3: GRPO for Repairer
            if error_samples:
                self.log("\n--- Step 3: Repairer GRPO ---")
                repairer_data = self._prepare_repairer_data(error_samples)
                new_repairer_adapter = self._train_grpo(
                    task="repairer",
                    adapter_path=self.repairer_adapter,
                    data=repairer_data,
                    reward_fn=self.repairer_reward_fn,
                    output_dir=round_dir / "repairer",
                )
                self.repairer_adapter = new_repairer_adapter
            else:
                self.log("No error samples, skipping repairer training")

            # Step 4: Evaluate round
            self._evaluate_round(round_dir, data)

        self.log("\n" + "=" * 70)
        self.log("Co-Evolution completed!")
        self.log(f"Final Detector Adapter: {self.detector_adapter}")
        self.log(f"Final Repairer Adapter: {self.repairer_adapter}")
        self.log("=" * 70)

    def _load_data(self, data_path: str) -> List[Dict]:
        """Load training data."""
        data = []
        with open(data_path, 'r') as f:
            for line in f:
                data.append(json.loads(line))
        return data

    def _prepare_detector_data(self, data: List[Dict]) -> List[Dict]:
        """
        Prepare data for detector GRPO.

        Each sample needs:
        - prompt: Detection prompt
        - metadata: Contains sql, gold_sql, db_id for reward
        """
        detector_data = []

        for sample in data:
            messages = sample.get('messages', [])
            prompt = ""
            for msg in messages:
                if msg['role'] == 'user':
                    prompt = msg['content']
                    break

            if prompt:
                detector_data.append({
                    'prompt': prompt,
                    'metadata': sample.get('metadata', {}),
                })

        return detector_data

    def _prepare_repairer_data(self, error_samples: List[Dict]) -> List[Dict]:
        """
        Prepare data for repairer GRPO.

        Each sample needs:
        - prompt: Repair prompt (includes error info)
        - metadata: Contains gold_sql, db_id for reward
        """
        repairer_data = []

        for sample in error_samples:
            # Build repair prompt
            meta = sample.get('metadata', {})
            prompt = sample.get('prompt', '')

            # Add error information to prompt
            detected_errors = sample.get('detected_errors', [])
            if detected_errors:
                error_info = f"\n\nDetected errors: {', '.join(detected_errors)}"
                prompt = prompt + error_info

            repairer_data.append({
                'prompt': prompt,
                'metadata': meta,
            })

        return repairer_data

    def _run_detector_inference(self, data: List[Dict]) -> List[Dict]:
        """
        Run detector inference to find error samples.

        TODO: Implement actual inference with vLLM
        For now, use metadata.
        """
        error_samples = []

        for sample in data:
            meta = sample.get('metadata', {})

            # Use ground truth for now
            # In real implementation, run detector inference
            is_correct = meta.get('is_correct', True)

            if not is_correct:
                messages = sample.get('messages', [])
                prompt = ""
                for msg in messages:
                    if msg['role'] == 'user':
                        prompt = msg['content']
                        break

                error_samples.append({
                    'prompt': prompt,
                    'metadata': meta,
                    'detected_errors': meta.get('error_types', ['unknown']),
                })

        return error_samples

    def _train_grpo(
        self,
        task: str,
        adapter_path: str,
        data: List[Dict],
        reward_fn: Any,
        output_dir: Path,
    ) -> str:
        """
        Train LoRA adapter with GRPO.

        Args:
            task: "detector" or "repairer"
            adapter_path: Current LoRA adapter path
            data: Training data
            reward_fn: Reward function
            output_dir: Output directory

        Returns:
            Path to new LoRA adapter (只保存 adapter，不 merge)
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        new_adapter_path = output_dir / "adapter"

        self.log(f"Training {task} with GRPO...")
        self.log(f"  Base Model: {self.config.base_model}")
        self.log(f"  Input Adapter: {adapter_path}")
        self.log(f"  Data: {len(data)} samples")
        self.log(f"  Output Adapter: {new_adapter_path}")

        # Save training data
        data_file = output_dir / "train_data.jsonl"
        with open(data_file, 'w') as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')

        # Use manual GRPO (veRL integration can be added later)
        return self._train_grpo_manual(task, adapter_path, data, reward_fn, output_dir)

    def _train_grpo_manual(
        self,
        task: str,
        adapter_path: str,
        data: List[Dict],
        reward_fn: Any,
        output_dir: Path,
    ) -> str:
        """
        Manual GRPO implementation.

        架构：
        - Base model 共享，只 load 一次
        - 加载已有的 LoRA adapter
        - 训练 adapter
        - 只保存 adapter（~50MB），不 merge
        """
        from peft import PeftModel
        import torch.nn.functional as F

        self.log(f"  Manual GRPO for {task}...")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        adapter_output = output_dir / "adapter"
        adapter_output.mkdir(parents=True, exist_ok=True)

        # Get shared base model
        base_model, tokenizer = self._get_base_model()

        # Load existing adapter on top of base model
        self.log(f"  Loading adapter: {adapter_path}")
        model = PeftModel.from_pretrained(
            base_model,
            adapter_path,
            is_trainable=True,  # Make adapter trainable!
        )
        model.print_trainable_parameters()

        # Optimizer - only optimize LoRA parameters
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=self.config.learning_rate
        )

        # Training loop
        model.train()
        num_batches = max(1, len(data) // self.config.batch_size)
        all_rewards = []

        for epoch in range(self.config.num_epochs_per_round):
            epoch_rewards = []

            for batch_idx in range(num_batches):
                start_idx = batch_idx * self.config.batch_size
                end_idx = min(start_idx + self.config.batch_size, len(data))
                batch = data[start_idx:end_idx]

                if not batch:
                    continue

                prompts = [item['prompt'] for item in batch]
                metadata = [item['metadata'] for item in batch]

                # Tokenize
                inputs = tokenizer(
                    prompts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=2048,
                ).to(device)

                # Sample G responses and compute rewards
                batch_rewards = []
                batch_responses = []

                for g in range(self.config.num_samples):
                    with torch.no_grad():
                        outputs = model.generate(
                            **inputs,
                            max_new_tokens=self.config.max_new_tokens,
                            temperature=self.config.temperature,
                            do_sample=True,
                            top_p=0.95,
                            pad_token_id=tokenizer.pad_token_id,
                        )

                    responses = tokenizer.batch_decode(
                        outputs[:, inputs['input_ids'].shape[1]:],
                        skip_special_tokens=True,
                    )
                    batch_responses.append(responses)

                    # Compute rewards
                    rewards = reward_fn(responses, prompts, metadata)
                    batch_rewards.append(rewards)

                # Convert to tensor [G, batch_size]
                rewards_tensor = torch.tensor(batch_rewards, device=device, dtype=torch.float32)

                # Group-relative advantage
                mean_rewards = rewards_tensor.mean(dim=0, keepdim=True)
                advantages = rewards_tensor - mean_rewards

                # Log rewards
                avg_reward = rewards_tensor.mean().item()
                epoch_rewards.append(avg_reward)

                if batch_idx % 5 == 0:
                    self.log(f"    Batch {batch_idx}/{num_batches}, Avg Reward: {avg_reward:.4f}")

            avg_epoch_reward = sum(epoch_rewards) / len(epoch_rewards) if epoch_rewards else 0
            all_rewards.append(avg_epoch_reward)
            self.log(f"  Epoch {epoch + 1} - Avg Reward: {avg_epoch_reward:.4f}")

        # Save ONLY the LoRA adapter (不 merge！只保存 adapter)
        self.log(f"  Saving LoRA adapter to: {adapter_output}")
        model.save_pretrained(adapter_output)
        # Note: tokenizer 已经在 base model 里，不需要重复保存

        # Save metrics
        metrics = {
            'task': task,
            'final_avg_reward': all_rewards[-1] if all_rewards else 0,
            'reward_history': all_rewards,
            'adapter_path': str(adapter_output),
            'base_model': self.config.base_model,
        }
        with open(output_dir / "metrics.json", 'w') as f:
            json.dump(metrics, f, indent=2)

        # Unload adapter from base model to free memory
        del model
        torch.cuda.empty_cache()

        # Return adapter path (下一轮直接加载这个 adapter)
        return str(adapter_output)

    def _evaluate_round(self, round_dir: Path, data: List[Dict]):
        """Evaluate and save round metrics."""
        self.log("\n--- Round Evaluation ---")

        # Load detector metrics if exists
        detector_metrics_file = round_dir / "detector" / "metrics.json"
        repairer_metrics_file = round_dir / "repairer" / "metrics.json"

        metrics = {
            'round': self.round_idx + 1,
            'base_model': self.config.base_model,
            'detector_adapter': self.detector_adapter,
            'repairer_adapter': self.repairer_adapter,
        }

        if detector_metrics_file.exists():
            with open(detector_metrics_file) as f:
                detector_metrics = json.load(f)
            metrics['detector_avg_reward'] = detector_metrics.get('final_avg_reward', 0)
            self.log(f"Detector Avg Reward: {metrics['detector_avg_reward']:.4f}")

        if repairer_metrics_file.exists():
            with open(repairer_metrics_file) as f:
                repairer_metrics = json.load(f)
            metrics['repairer_avg_reward'] = repairer_metrics.get('final_avg_reward', 0)
            self.log(f"Repairer Avg Reward: {metrics['repairer_avg_reward']:.4f}")

        with open(round_dir / "round_metrics.json", 'w') as f:
            json.dump(metrics, f, indent=2)


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Co-Evolution GRPO Training for Detector and Repairer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Co-Evolution Pipeline:
  Both Detector and Repairer are optimized with GRPO.

  Detector GRPO:
    - Input: SQL + schema + question
    - Output: Is correct? + error types
    - Reward: Detection accuracy (verified by execution)

  Repairer GRPO:
    - Input: Error SQL + schema + question + detected errors
    - Output: Repaired SQL
    - Reward: Execution match with gold SQL

Prerequisites:
    pip install verl[all]

    # Train initial SFT models
    python finetuning/scripts/train.py --task detector --method sft
    python finetuning/scripts/train.py --task repairer --method sft

Examples:
    python finetuning/scripts/evolution_train.py \\
        --detector-path checkpoints/detector_sft \\
        --repairer-path checkpoints/repairer_sft \\
        --data-path finetuning/data/qwen3-4b/evolution_data.jsonl \\
        --db-root data/spider/database \\
        --num-rounds 3 \\
        --output-dir checkpoints/evolution
        """
    )

    # Model paths
    parser.add_argument("--detector-path", type=str, default=None,
                        help="Path to detector SFT checkpoint")
    parser.add_argument("--repairer-path", type=str, default=None,
                        help="Path to repairer SFT checkpoint")
    parser.add_argument("--base-model", type=str,
                        default="/mnt/shared-storage-user/zhoujiawei/simple_pj_SQL/SQL-R2/models/qwen3-4b")

    # Data
    parser.add_argument("--data-path", type=str,
                        default="finetuning/data/qwen3-4b/evolution_data.jsonl")
    parser.add_argument("--db-root", type=str,
                        default="data/spider/database")
    parser.add_argument("--output-dir", type=str,
                        default="checkpoints/evolution")

    # Evolution settings
    parser.add_argument("--num-rounds", type=int, default=3,
                        help="Number of co-evolution rounds")

    # GRPO settings
    parser.add_argument("--num-samples", type=int, default=4,
                        help="Number of samples per prompt (G)")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--kl-coef", type=float, default=0.05)
    parser.add_argument("--clip-ratio", type=float, default=0.2)

    # Training
    parser.add_argument("--epochs-per-round", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--num-gpus", type=int, default=8)

    # LoRA
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--no-lora", action="store_true",
                        help="Disable LoRA")

    args = parser.parse_args()

    config = CoEvolutionConfig(
        detector_path=args.detector_path,
        repairer_path=args.repairer_path,
        base_model=args.base_model,
        data_path=args.data_path,
        db_root=args.db_root,
        output_dir=args.output_dir,
        num_rounds=args.num_rounds,
        num_samples=args.num_samples,
        temperature=args.temperature,
        kl_coef=args.kl_coef,
        clip_ratio=args.clip_ratio,
        num_epochs_per_round=args.epochs_per_round,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        num_gpus=args.num_gpus,
        use_lora=not args.no_lora,
        lora_rank=args.lora_rank,
    )

    trainer = CoEvolutionTrainer(config)
    trainer.run()


if __name__ == "__main__":
    main()
