"""
Shared import compatibility bridge preferring root env.py and train_baseline.py
(origin/main canonical modules) with fallback to src.env / src.train.
"""
from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]


def ensure_repo_root_on_path() -> Path:
    """Ensure the repository root is on sys.path so root env/train_baseline resolve cleanly."""
    root_str = str(REPO_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return REPO_ROOT


ensure_repo_root_on_path()

try:
    from env import TIER_NAMES, EnvConfig, SurviveAkhirBulanEnv
except ImportError:
    from src.env import TIER_NAMES, EnvConfig, SurviveAkhirBulanEnv

try:
    from train_baseline import EVAL_SEED0, Discretizer, safe_action_masks, valid_actions
except ImportError:
    from src.train import EVAL_SEED0, Discretizer, safe_action_masks, valid_actions

__all__ = [
    "REPO_ROOT",
    "Discretizer",
    "EVAL_SEED0",
    "EnvConfig",
    "SurviveAkhirBulanEnv",
    "TIER_NAMES",
    "ensure_repo_root_on_path",
    "safe_action_masks",
    "valid_actions",
]
