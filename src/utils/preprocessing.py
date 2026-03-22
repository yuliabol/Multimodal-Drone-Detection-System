"""
Common preprocessing utilities
Used by both audio and video pipelines
"""

import os
import yaml
import random
import numpy as np


def load_config(config_path: str = "configs/config.yaml") -> dict:
    """Load configuration from YAML file"""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def set_seed(seed: int = 42) -> None:
    """Set seed for result reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_device():
    """Return available device (cuda / mps / cpu)"""
    try:
        import torch
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
    except ImportError:
        pass
    return "cpu"


def ensure_dir(path: str) -> str:
    """Create directory if it doesn't exist"""
    os.makedirs(path, exist_ok=True)
    return path