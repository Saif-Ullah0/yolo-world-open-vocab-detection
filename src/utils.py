"""Common utilities for seeding, path management, and hardware logging."""

from __future__ import annotations

import os
import platform
import random
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = PROJECT_ROOT / "weights"
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"
CACHE_DIR = PROJECT_ROOT / ".cache"


def ensure_project_dirs() -> None:
    """Create standard project subdirectories if they do not exist."""
    for directory in (WEIGHTS_DIR, DATA_DIR, RESULTS_DIR, FIGURES_DIR, CACHE_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def configure_local_caches() -> None:
    """Route library caches inside the project folder to avoid external writes."""
    ensure_project_dirs()
    os.environ.setdefault("YOLO_CONFIG_DIR", str(CACHE_DIR / "ultralytics"))
    os.environ.setdefault("TORCH_HOME", str(CACHE_DIR / "torch"))
    os.environ.setdefault("HF_HOME", str(CACHE_DIR / "huggingface"))
    os.environ.setdefault("MPLCONFIGDIR", str(CACHE_DIR / "matplotlib"))


def set_seed(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def get_device_info() -> dict[str, Any]:
    """Collect compute device, Python, PyTorch, and CUDA metadata."""
    info: dict[str, Any] = {
        "os": f"{platform.system()} {platform.release()}",
        "python_version": platform.python_version(),
        "processor": platform.processor() or "unknown",
        "device": "cpu",
        "device_name": platform.processor() or "CPU",
        "torch_version": None,
        "cuda_available": False,
        "cuda_version": None,
    }

    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            info["device"] = "cuda:0"
            info["device_name"] = torch.cuda.get_device_name(0)
        else:
            info["device"] = "cpu"
            info["device_name"] = f"CPU ({platform.processor() or 'x86_64'})"
    except ImportError:
        pass

    return info
