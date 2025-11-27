"""
Prompt Building Utilities.

Provides common functions for building chat prompts.
"""

from typing import List, Dict
from transformers import AutoTokenizer


def make_chat_message(question: str) -> List[Dict]:
    """
    Create chat message format.

    Args:
        question: User question/prompt text

    Returns:
        List of message dicts in chat format
    """
    return [{"role": "user", "content": question}]


def make_chat_prompt(tokenizer: AutoTokenizer, messages: List[Dict]) -> str:
    """
    Apply chat template to messages.

    Args:
        tokenizer: Tokenizer with chat template
        messages: List of message dicts

    Returns:
        Formatted prompt string
    """
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def render_chat_template(tokenizer: AutoTokenizer, prompt: str) -> str:
    """
    Render a single prompt as chat template.

    Args:
        tokenizer: Tokenizer with chat template
        prompt: Raw prompt text

    Returns:
        Formatted prompt string with chat template applied
    """
    chat_message = make_chat_message(prompt)
    return make_chat_prompt(tokenizer, chat_message)
