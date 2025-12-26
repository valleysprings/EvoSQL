"""
Training for SQL Critic (Detector).

Corresponds to: sh/multi_turn/critic-train/

Components:
- format_training_data: Convert filtered data to LlamaFactory/RL format
- train_star: STaR (Self-Taught Reasoner) training loop
- merge_lora: Merge LoRA adapters into base model
"""

__all__ = []
