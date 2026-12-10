"""
Cached model loaders and unified predict_action() adapter for Streamlit UI.

Supports MaskablePPO, Tabular Monte-Carlo Q-tables, rule_pace_gizi heuristic,
static tier baselines (always_0/1/2), and safe graceful fallback if weights or
heavy dependencies are missing.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import streamlit as st

try:
    from src.env import SurviveAkhirBulanEnv
    from src.train import Discretizer, safe_action_masks, valid_actions
except ImportError:
    from env import SurviveAkhirBulanEnv
    from train import Discretizer, safe_action_masks, valid_actions

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = REPO_ROOT / "models"

DEFAULT_MODEL_CANDIDATES = (
    MODELS_DIR / "ppo_anak_kos.zip",
    MODELS_DIR / "ppo_seed0.zip",
    MODELS_DIR / "ppo_seed1.zip",
    MODELS_DIR / "ppo_seed2.zip",
)

DEFAULT_QTABLE_CANDIDATES = (
    MODELS_DIR / "qtable_mc_seed0.npy",
    MODELS_DIR / "qtable_mc_seed1.npy",
    MODELS_DIR / "qtable_mc_seed2.npy",
)

POLICY_LABELS = {
    "ppo": "MaskablePPO (Agen RL Utama)",
    "mc": "Monte-Carlo Tabular (Agen RL)",
    "rule": "Rule Pace-Gizi (Heuristik)",
    "always_0": "Always Mode Darurat (Tier 0)",
    "always_1": "Always Mode Warteg (Tier 1)",
    "always_2": "Always Mode Sehat / Sultan (Tier 2)",
    "manual": "Manual Play (Pilihan Pengguna)",
}

_DISCRETIZER = Discretizer()


def resolve_existing_path(
    explicit_path: str | Path | None,
    candidates: tuple[Path, ...],
) -> Optional[Path]:
    """Return an existing file path from an explicit override, or the first valid default."""
    if explicit_path is not None:
        p = Path(explicit_path)
        if not p.is_absolute():
            p = REPO_ROOT / p
        return p if p.exists() else None
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


@st.cache_resource(show_spinner=False)
def load_ppo_model(model_path: str):
    """Load and cache MaskablePPO checkpoint on CPU once per Streamlit server process."""
    from sb3_contrib import MaskablePPO

    return MaskablePPO.load(model_path, device="cpu")


@st.cache_resource(show_spinner=False)
def load_mc_qtable(qtable_path: str) -> np.ndarray:
    """Load and cache a tabular Monte-Carlo Q-table array."""
    return np.load(qtable_path)


def rule_pace_gizi(obs: np.ndarray) -> int:
    """Heuristic baseline matching src/env.py and src/train.py."""
    gizi = float(obs[1]) * 100.0
    pace = float(obs[4])
    if gizi < 55.0:
        return 1 if pace < 0.9 else 2
    return 0 if pace < 0.8 else 1


def get_policy_availability(
    model_path: str | Path | None = None,
    qtable_path: str | Path | None = None,
) -> dict[str, dict]:
    """Inspect whether RL model artifacts and packages are ready for inference."""
    ppo_file = resolve_existing_path(model_path, DEFAULT_MODEL_CANDIDATES)
    mc_file = resolve_existing_path(qtable_path, DEFAULT_QTABLE_CANDIDATES)

    ppo_pkg_ok = True
    ppo_pkg_error = None
    try:
        import sb3_contrib  # noqa: F401
        import torch  # noqa: F401
    except Exception as exc:  # pragma: no cover - defensive runtime check
        ppo_pkg_ok = False
        ppo_pkg_error = str(exc)

    return {
        "ppo": {
            "available": bool(ppo_file and ppo_pkg_ok),
            "path": str(ppo_file) if ppo_file else None,
            "reason": (
                None
                if (ppo_file and ppo_pkg_ok)
                else (ppo_pkg_error or "Berkas model PPO (ppo_anak_kos.zip / ppo_seed0.zip) belum ditemukan.")
            ),
        },
        "mc": {
            "available": bool(mc_file),
            "path": str(mc_file) if mc_file else None,
            "reason": None if mc_file else "Berkas Q-table Monte-Carlo (qtable_mc_seed0.npy) belum ditemukan.",
        },
        "rule": {"available": True, "path": None, "reason": None},
        "always_0": {"available": True, "path": None, "reason": None},
        "always_1": {"available": True, "path": None, "reason": None},
        "always_2": {"available": True, "path": None, "reason": None},
        "manual": {"available": True, "path": None, "reason": None},
    }


def predict_action_with_meta(
    policy_type: str,
    env: SurviveAkhirBulanEnv,
    obs: np.ndarray,
    model_path: str | Path | None = None,
    qtable_path: str | Path | None = None,
) -> tuple[int, str, Optional[str]]:
    """
    Predict discrete meal tier action in {0, 1, 2}, returning
    (action, effective_policy_type, fallback_reason).
    """
    if policy_type == "always_0":
        return 0, "always_0", None
    if policy_type == "always_1":
        return 1, "always_1", None
    if policy_type == "always_2":
        return 2, "always_2", None
    if policy_type == "rule":
        return rule_pace_gizi(obs), "rule", None

    if policy_type == "ppo":
        ppo_file = resolve_existing_path(model_path, DEFAULT_MODEL_CANDIDATES)
        if ppo_file is not None:
            try:
                model = load_ppo_model(str(ppo_file))
                mask = safe_action_masks(env)
                action, _ = model.predict(obs, action_masks=mask, deterministic=True)
                return int(np.asarray(action).item()), "ppo", None
            except Exception as exc:
                reason = f"Gagal memuat MaskablePPO ({exc}); beralih sementara."
        else:
            reason = "Bobot MaskablePPO belum ditemukan di models/; beralih sementara."

        # Try Monte-Carlo fallback first, then heuristic rule_pace_gizi.
        mc_file = resolve_existing_path(qtable_path, DEFAULT_QTABLE_CANDIDATES)
        if mc_file is not None:
            try:
                q_table = load_mc_qtable(str(mc_file))
                ok = valid_actions(env)
                state_idx = _DISCRETIZER(obs)
                action = int(ok[np.argmax(q_table[state_idx, ok])])
                return action, "mc", f"{reason} Menggunakan MonteCarlo ({mc_file.name})."
            except Exception:
                pass

        return rule_pace_gizi(obs), "rule", f"{reason} Menggunakan Rule Pace-Gizi."

    if policy_type == "mc":
        mc_file = resolve_existing_path(qtable_path, DEFAULT_QTABLE_CANDIDATES)
        if mc_file is not None:
            try:
                q_table = load_mc_qtable(str(mc_file))
                ok = valid_actions(env)
                state_idx = _DISCRETIZER(obs)
                action = int(ok[np.argmax(q_table[state_idx, ok])])
                return action, "mc", None
            except Exception as exc:
                return (
                    rule_pace_gizi(obs),
                    "rule",
                    f"Gagal memuat Q-table Monte-Carlo ({exc}); menggunakan Rule Pace-Gizi.",
                )
        return (
            rule_pace_gizi(obs),
            "rule",
            "Berkas qtable_mc_seed0.npy belum tersedia di models/; menggunakan Rule Pace-Gizi.",
        )

    raise ValueError(f"Policy type tidak dikenal untuk inferensi otomatis: {policy_type}")


def predict_action(
    policy_type: str,
    env: SurviveAkhirBulanEnv,
    obs: np.ndarray,
    model_path: str | Path | None = None,
    qtable_path: str | Path | None = None,
) -> int:
    """Unified policy-agnostic prediction signature for Streamlit views and tests."""
    action, _, _ = predict_action_with_meta(
        policy_type=policy_type,
        env=env,
        obs=obs,
        model_path=model_path,
        qtable_path=qtable_path,
    )
    return action
