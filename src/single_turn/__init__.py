"""
Single-Turn (Single-Pass) Inference and Evaluation.

This module provides:
- inference_dp.py: Data-parallel inference using vLLM
- evaluation_bird_post.py: BIRD dataset evaluation
- evaluation_spider_post.py: Spider dataset evaluation

Usage:
    # Run inference
    python src/single_turn/inference_dp.py --nl2sql_ckpt_path models/qwen3-4b ...

    # Run evaluation
    python src/single_turn/evaluation_bird_post.py --pred pred.json --gold gold.json ...
"""
