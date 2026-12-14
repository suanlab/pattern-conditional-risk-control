"""Centralized seed control for reproducible runs.

Use ``set_global_seed`` at the start of every experiment script to control
Python ``random``, NumPy, PyTorch CPU/CUDA, and DataLoader workers.
``deterministic=True`` additionally pins CuDNN to deterministic kernels at the
cost of throughput.
"""
from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_global_seed(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy, PyTorch (CPU + CUDA) from a single value.

    Args:
        seed: integer seed shared across libraries.
        deterministic: if True, also forces CuDNN deterministic kernels and
            disables benchmarking. This makes runs bit-exactly reproducible at
            the cost of throughput; leave False for normal training.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def make_dataloader_generator(seed: int) -> torch.Generator:
    """Return a CPU torch.Generator seeded for DataLoader shuffling.

    Pass via ``DataLoader(..., generator=make_dataloader_generator(seed))``.
    """
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def get_seed_state() -> dict:
    """Snapshot RNG state for diagnostics. Persist alongside experiment outputs."""
    state = {
        "python_random": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state().tolist(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state().tolist()
    return state
