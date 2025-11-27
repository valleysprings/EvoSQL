"""
Checkpoint Management.

Provides functions for saving and loading iteration checkpoints.
"""

import re
import pickle
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple


def load_latest_checkpoint(checkpoint_dir: str) -> Tuple[Optional[List[Dict]], int]:
    """
    Load the latest iteration checkpoint.

    Args:
        checkpoint_dir: Directory containing checkpoint files

    Returns:
        Tuple of (problems_list, iteration_number)
        Returns (None, -1) if no checkpoint found
    """
    checkpoint_dir = Path(checkpoint_dir)

    pattern = re.compile(r"iter_(\d+)\.pkl$")
    max_iter = -1
    latest_file = None

    if not checkpoint_dir.exists():
        return None, -1

    for file in checkpoint_dir.iterdir():
        if file.is_file():
            match = pattern.match(file.name)
            if match:
                i = int(match.group(1))
                if i > max_iter:
                    max_iter = i
                    latest_file = file

    if latest_file is None:
        return None, -1

    with open(latest_file, "rb") as f:
        data = pickle.load(f)

    print(f"Loaded checkpoint from {latest_file} (iteration {max_iter})")
    return data, max_iter


def save_checkpoint(problems: List[Dict], checkpoint_dir: str, iteration: int) -> str:
    """
    Save checkpoint for current iteration.

    Args:
        problems: List of problem dicts to save
        checkpoint_dir: Directory to save checkpoint
        iteration: Current iteration number

    Returns:
        Path to saved checkpoint file
    """
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_file = checkpoint_dir / f"iter_{iteration}.pkl"
    with open(checkpoint_file, "wb") as f:
        pickle.dump(problems, f)

    print(f"Saved checkpoint to {checkpoint_file}")
    return str(checkpoint_file)
