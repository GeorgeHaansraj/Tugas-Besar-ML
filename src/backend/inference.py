"""
Cached model loaders, experiment registry, and unified predict_action() adapter
for Streamlit UI.

Supports MaskablePPO ([64] and legacy [64, 64], single seed or 3-seed majority
voting ensemble), Tabular Monte-Carlo Q-tables, rule_pace_gizi heuristic,
static tier baselines (always_0/1/2), and safe graceful fallback if weights or
heavy dependencies are missing.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import streamlit as st

try:
    from src.backend._env_compat import (
        REPO_ROOT,
        Discretizer,
        SurviveAkhirBulanEnv,
        safe_action_masks,
        valid_actions,
    )
except ImportError:
    from backend._env_compat import (
        REPO_ROOT,
        Discretizer,
        SurviveAkhirBulanEnv,
        safe_action_masks,
        valid_actions,
    )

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

EXPERIMENT_PRESETS: dict[str, dict] = {
    "ppo-pinaltyStreak-eventsOff": {
        "label": "PPO [64] • Streak Penalty • Events Off",
        "algo": "ppo",
        "net_arch": "[64]",
        "events": False,
        "penalty_streak": True,
        "ent_coef": 0.01,
        "recommended": True,
    },
    "ppo-eventsOff": {
        "label": "PPO [64] • Events Off",
        "algo": "ppo",
        "net_arch": "[64]",
        "events": False,
        "penalty_streak": False,
        "ent_coef": 0.01,
        "recommended": True,
    },
    "ppo-entCoef0.002-pinaltyStreak-eventsOff": {
        "label": "PPO [64] • Streak Penalty • Events Off (ent=0.002)",
        "algo": "ppo",
        "net_arch": "[64]",
        "events": False,
        "penalty_streak": True,
        "ent_coef": 0.002,
        "recommended": False,
    },
    "ppo-entCoef0.002-eventsOff": {
        "label": "PPO [64] • Events Off (ent=0.002)",
        "algo": "ppo",
        "net_arch": "[64]",
        "events": False,
        "penalty_streak": False,
        "ent_coef": 0.002,
        "recommended": False,
    },
    "deep-ppo-eventsOff": {
        "label": "Deep PPO [64, 64] • Events Off (Legacy)",
        "algo": "ppo",
        "net_arch": "[64, 64]",
        "events": False,
        "penalty_streak": False,
        "ent_coef": 0.01,
        "recommended": False,
    },
    "ppo-entCoef0.002-pinaltyStreak-eventsOn": {
        "label": "PPO [64] • Streak Penalty • Events On (ent=0.002)",
        "algo": "ppo",
        "net_arch": "[64]",
        "events": True,
        "penalty_streak": True,
        "ent_coef": 0.002,
        "recommended": True,
    },
    "ppo-eventsOn": {
        "label": "PPO [64] • Events On",
        "algo": "ppo",
        "net_arch": "[64]",
        "events": True,
        "penalty_streak": False,
        "ent_coef": 0.01,
        "recommended": True,
    },
    "ppo-pinaltyStreak-eventsOn": {
        "label": "PPO [64] • Streak Penalty • Events On",
        "algo": "ppo",
        "net_arch": "[64]",
        "events": True,
        "penalty_streak": True,
        "ent_coef": 0.01,
        "recommended": False,
    },
    "ppo-entCoef0.002-eventsOn": {
        "label": "PPO [64] • Events On (ent=0.002)",
        "algo": "ppo",
        "net_arch": "[64]",
        "events": True,
        "penalty_streak": False,
        "ent_coef": 0.002,
        "recommended": False,
    },
    "mc-eventsOff": {
        "label": "Monte-Carlo Tabular • Events Off",
        "algo": "mc",
        "net_arch": "Tabular (520 state)",
        "events": False,
        "penalty_streak": False,
        "ent_coef": None,
        "recommended": True,
    },
    "mc-pinaltyStreak-eventsOff": {
        "label": "Monte-Carlo Tabular • Streak Penalty • Events Off",
        "algo": "mc",
        "net_arch": "Tabular (520 state)",
        "events": False,
        "penalty_streak": True,
        "ent_coef": None,
        "recommended": False,
    },
    "mc-eventsOn": {
        "label": "Monte-Carlo Tabular • Events On",
        "algo": "mc",
        "net_arch": "Tabular (520 state)",
        "events": True,
        "penalty_streak": False,
        "ent_coef": None,
        "recommended": True,
    },
    "mc-pinaltyStreak-eventsOn": {
        "label": "Monte-Carlo Tabular • Streak Penalty • Events On",
        "algo": "mc",
        "net_arch": "Tabular (520 state)",
        "events": True,
        "penalty_streak": True,
        "ent_coef": None,
        "recommended": False,
    },
}

DEFAULT_EXPERIMENT_MAP: dict[tuple[str, bool], tuple[str, ...]] = {
    ("ppo", False): (
        "ppo-pinaltyStreak-eventsOff",
        "ppo-eventsOff",
        "ppo-entCoef0.002-pinaltyStreak-eventsOff",
    ),
    ("ppo", True): (
        "ppo-entCoef0.002-pinaltyStreak-eventsOn",
        "ppo-eventsOn",
        "ppo-pinaltyStreak-eventsOn",
    ),
    ("mc", False): (
        "mc-eventsOff",
        "mc-pinaltyStreak-eventsOff",
    ),
    ("mc", True): (
        "mc-eventsOn",
        "mc-pinaltyStreak-eventsOn",
    ),
}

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


def _safe_load_json(path: Path) -> Optional[dict]:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _infer_experiment_meta(exp_dir: Path, results: Optional[dict]) -> dict:
    preset = EXPERIMENT_PRESETS.get(exp_dir.name)
    args = (results or {}).get("args") or {}
    name_lower = exp_dir.name.lower()

    if preset is not None:
        return dict(preset)

    algo = str(args.get("algo") or ("mc" if name_lower.startswith("mc-") else "ppo"))
    events = bool(args.get("enable_events")) if "enable_events" in args else ("eventson" in name_lower)
    penalty = "pinaltystreak" in name_lower or "penaltystreak" in name_lower
    if algo == "mc":
        net_arch = "Tabular (520 state)"
        ent_coef = None
    elif "deep" in name_lower:
        net_arch = "[64, 64]"
        ent_coef = args.get("ent_coef", 0.01)
    else:
        net_arch = "[64]"
        ent_coef = args.get("ent_coef", 0.01)

    return {
        "label": exp_dir.name,
        "algo": algo,
        "net_arch": net_arch,
        "events": events,
        "penalty_streak": penalty,
        "ent_coef": ent_coef,
        "recommended": False,
    }


def _extract_seed_files(exp_dir: Path, algo: str) -> dict[int, Path]:
    prefix = "qtable_mc_seed" if algo == "mc" else "ppo_seed"
    suffix = ".npy" if algo == "mc" else ".zip"
    seeds: dict[int, Path] = {}
    for idx in range(10):
        candidate = exp_dir / f"{prefix}{idx}{suffix}"
        if candidate.is_file():
            seeds[idx] = candidate
    return seeds


@st.cache_data(show_spinner=False)
def _discover_experiments_cached(root_str: str) -> list[dict]:
    root = Path(root_str)
    if not root.exists() or not root.is_dir():
        return []

    preset_order = list(EXPERIMENT_PRESETS.keys())
    subdirs = [d for d in root.iterdir() if d.is_dir()]
    subdirs.sort(
        key=lambda d: (preset_order.index(d.name) if d.name in preset_order else 999, d.name.lower())
    )

    discovered: list[dict] = []
    for exp_dir in subdirs:
        results = _safe_load_json(exp_dir / "results.json")
        meta = _infer_experiment_meta(exp_dir, results)
        algo = meta["algo"]
        seed_files = _extract_seed_files(exp_dir, algo)
        if not seed_files and results is None:
            continue

        per_seed = (results or {}).get("rl_per_seed") or []
        best_seed = 0
        if per_seed:
            valid_indices = [i for i in range(len(per_seed)) if not seed_files or i in seed_files]
            if valid_indices:
                best_seed = max(valid_indices, key=lambda i: float(per_seed[i].get("return", float("-inf"))))
        elif seed_files:
            best_seed = min(seed_files.keys())

        demo_file = exp_dir / "demo_episode.txt"
        args = (results or {}).get("args") or {}
        discovered.append(
            {
                "exp_id": exp_dir.name,
                "dir": exp_dir,
                "label": meta["label"],
                "algo": algo,
                "net_arch": meta["net_arch"],
                "events": bool(meta["events"]),
                "penalty_streak": bool(meta["penalty_streak"]),
                "ent_coef": meta["ent_coef"],
                "recommended": bool(meta["recommended"]),
                "seed_files": seed_files,
                "seeds_available": sorted(seed_files.keys()),
                "best_seed": int(best_seed),
                "has_demo": demo_file.is_file(),
                "demo_path": demo_file if demo_file.is_file() else None,
                "results_path": (exp_dir / "results.json") if results is not None else None,
                "results": results,
                "args": args,
                "rl_mean": (results or {}).get("rl_mean") or {},
                "rl_std": (results or {}).get("rl_std") or {},
                "rl_per_seed": per_seed,
                "rule_pace_gizi": ((results or {}).get("baseline") or {}).get("rule_pace_gizi") or {},
            }
        )
    return discovered


def discover_experiments(models_dir: str | Path | None = None) -> list[dict]:
    """Scan models/*/ experiment directories and return normalized metadata (cached)."""
    root = (Path(models_dir) if models_dir is not None else MODELS_DIR).resolve()
    return _discover_experiments_cached(str(root))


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


def _check_ppo_packages() -> tuple[bool, Optional[str]]:
    try:
        import sb3_contrib  # noqa: F401
        import torch  # noqa: F401
        return True, None
    except Exception as exc:  # pragma: no cover - defensive runtime check
        return False, str(exc)


def resolve_model_artifact(
    policy_type: str,
    experiment_id: str = "auto",
    seed_choice: str | int = "best",
    enable_events: bool = False,
    explicit_path: str | Path | None = None,
    models_dir: str | Path | None = None,
) -> dict:
    """Resolve checkpoint/Q-table path(s) for PPO or Monte-Carlo from experiments or explicit path."""
    if policy_type not in ("ppo", "mc"):
        raise ValueError(f"resolve_model_artifact hanya mendukung 'ppo' atau 'mc', diterima: {policy_type}")

    if explicit_path is not None:
        resolved = resolve_existing_path(explicit_path, ())
        if resolved is None:
            return {
                "available": False,
                "paths": [],
                "primary_path": None,
                "experiment_id": None,
                "seed_used": None,
                "best_seed": 0,
                "net_arch": None,
                "trained_events": None,
                "is_ensemble": False,
                "label": None,
                "reason": f"Berkas model eksplisit tidak ditemukan: {explicit_path}",
            }
        return {
            "available": True,
            "paths": [resolved],
            "primary_path": resolved,
            "experiment_id": "custom",
            "seed_used": resolved.stem,
            "best_seed": 0,
            "net_arch": "Custom" if policy_type == "ppo" else "Tabular (520 state)",
            "trained_events": None,
            "is_ensemble": False,
            "label": resolved.name,
            "reason": None,
        }

    experiments = [e for e in discover_experiments(models_dir) if e["algo"] == policy_type and e["seed_files"]]
    by_id = {e["exp_id"]: e for e in experiments}

    selected_exp: Optional[dict] = None
    if experiment_id and experiment_id != "auto":
        selected_exp = by_id.get(experiment_id)
        if selected_exp is None:
            return {
                "available": False,
                "paths": [],
                "primary_path": None,
                "experiment_id": experiment_id,
                "seed_used": None,
                "best_seed": 0,
                "net_arch": None,
                "trained_events": None,
                "is_ensemble": False,
                "label": None,
                "reason": f"Eksperimen '{experiment_id}' tidak ditemukan atau belum memiliki bobot {policy_type}.",
            }
    else:
        for cand_id in DEFAULT_EXPERIMENT_MAP.get((policy_type, bool(enable_events)), ()):
            if cand_id in by_id:
                selected_exp = by_id[cand_id]
                break
        if selected_exp is None and experiments:
            selected_exp = experiments[0]

    if selected_exp is None:
        fallback_candidates = DEFAULT_MODEL_CANDIDATES if policy_type == "ppo" else DEFAULT_QTABLE_CANDIDATES
        legacy_path = resolve_existing_path(None, fallback_candidates)
        if legacy_path is None:
            msg = (
                "Berkas model PPO (models/*/ppo_seed*.zip atau models/ppo_seed0.zip) belum ditemukan."
                if policy_type == "ppo"
                else "Berkas Q-table Monte-Carlo (models/*/qtable_mc_seed*.npy) belum ditemukan."
            )
            return {
                "available": False,
                "paths": [],
                "primary_path": None,
                "experiment_id": None,
                "seed_used": None,
                "best_seed": 0,
                "net_arch": None,
                "trained_events": None,
                "is_ensemble": False,
                "label": None,
                "reason": msg,
            }
        return {
            "available": True,
            "paths": [legacy_path],
            "primary_path": legacy_path,
            "experiment_id": "root-legacy",
            "seed_used": legacy_path.stem,
            "best_seed": 0,
            "net_arch": "Legacy" if policy_type == "ppo" else "Tabular (520 state)",
            "trained_events": None,
            "is_ensemble": False,
            "label": legacy_path.name,
            "reason": None,
        }

    seed_files: dict[int, Path] = selected_exp["seed_files"]
    best_seed = int(selected_exp["best_seed"])
    if best_seed not in seed_files:
        best_seed = min(seed_files.keys())

    choice_norm = str(seed_choice).strip().lower()
    if choice_norm == "ensemble" and policy_type == "ppo" and len(seed_files) >= 2:
        ordered_seeds = sorted(seed_files.keys())
        return {
            "available": True,
            "paths": [seed_files[s] for s in ordered_seeds],
            "primary_path": seed_files[best_seed],
            "experiment_id": selected_exp["exp_id"],
            "seed_used": "ensemble",
            "seed_list": ordered_seeds,
            "best_seed": best_seed,
            "net_arch": selected_exp["net_arch"],
            "trained_events": selected_exp["events"],
            "is_ensemble": True,
            "label": f"{selected_exp['exp_id']} • Ensemble ({len(ordered_seeds)} Seed)",
            "reason": None,
        }

    if choice_norm in ("best", "ensemble", ""):
        target_seed = best_seed
    else:
        try:
            target_seed = int(choice_norm)
        except ValueError:
            target_seed = best_seed

    if target_seed not in seed_files:
        target_seed = best_seed

    chosen_path = seed_files[target_seed]
    return {
        "available": True,
        "paths": [chosen_path],
        "primary_path": chosen_path,
        "experiment_id": selected_exp["exp_id"],
        "seed_used": target_seed,
        "seed_list": [target_seed],
        "best_seed": best_seed,
        "net_arch": selected_exp["net_arch"],
        "trained_events": selected_exp["events"],
        "is_ensemble": False,
        "label": f"{selected_exp['exp_id']} • Seed {target_seed} ({selected_exp['net_arch']})",
        "reason": None,
    }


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
    """Heuristic baseline matching root env.py and train_baseline.py."""
    gizi = float(obs[1]) * 100.0
    pace = float(obs[4])
    if gizi < 55.0:
        return 1 if pace < 0.9 else 2
    return 0 if pace < 0.8 else 1


def get_policy_availability(
    model_path: str | Path | None = None,
    qtable_path: str | Path | None = None,
    experiment_id: str = "auto",
    mc_experiment_id: str = "auto",
    seed_choice: str | int = "best",
    enable_events: bool = False,
) -> dict[str, dict]:
    """Inspect whether RL model artifacts and packages are ready for inference."""
    ppo_exp = experiment_id if str(experiment_id).startswith(("ppo-", "deep-ppo-")) else "auto"
    mc_exp = (
        mc_experiment_id
        if mc_experiment_id != "auto"
        else (experiment_id if str(experiment_id).startswith("mc-") else "auto")
    )

    ppo_art = resolve_model_artifact(
        "ppo",
        experiment_id=ppo_exp,
        seed_choice=seed_choice,
        enable_events=enable_events,
        explicit_path=model_path,
    )
    mc_art = resolve_model_artifact(
        "mc",
        experiment_id=mc_exp,
        seed_choice=seed_choice if str(seed_choice) != "ensemble" else "best",
        enable_events=enable_events,
        explicit_path=qtable_path,
    )

    ppo_pkg_ok, ppo_pkg_error = _check_ppo_packages()
    ppo_ready = bool(ppo_art["available"] and ppo_pkg_ok)
    ppo_reason = None if ppo_ready else (ppo_pkg_error or ppo_art["reason"])

    return {
        "ppo": {
            "available": ppo_ready,
            "path": str(ppo_art["primary_path"]) if ppo_art["primary_path"] else None,
            "experiment_id": ppo_art["experiment_id"],
            "seed_used": ppo_art["seed_used"],
            "net_arch": ppo_art["net_arch"],
            "trained_events": ppo_art["trained_events"],
            "label": ppo_art["label"],
            "reason": ppo_reason,
        },
        "mc": {
            "available": bool(mc_art["available"]),
            "path": str(mc_art["primary_path"]) if mc_art["primary_path"] else None,
            "experiment_id": mc_art["experiment_id"],
            "seed_used": mc_art["seed_used"],
            "net_arch": mc_art["net_arch"],
            "trained_events": mc_art["trained_events"],
            "label": mc_art["label"],
            "reason": mc_art["reason"],
        },
        "rule": {"available": True, "path": None, "reason": None},
        "always_0": {"available": True, "path": None, "reason": None},
        "always_1": {"available": True, "path": None, "reason": None},
        "always_2": {"available": True, "path": None, "reason": None},
        "manual": {"available": True, "path": None, "reason": None},
    }


def _predict_ppo_artifact(artifact: dict, env: SurviveAkhirBulanEnv, obs: np.ndarray) -> int:
    mask = safe_action_masks(env)
    paths: list[Path] = artifact["paths"]
    if artifact.get("is_ensemble") and len(paths) >= 2:
        votes = []
        for path in paths:
            model = load_ppo_model(str(path))
            act, _ = model.predict(obs, action_masks=mask, deterministic=True)
            votes.append(int(np.asarray(act).item()))
        counts = np.bincount(votes, minlength=3)
        max_votes = int(counts.max())
        if int((counts == max_votes).sum()) == 1:
            return int(counts.argmax())
        seed_list = artifact.get("seed_list") or list(range(len(paths)))
        best_seed = artifact.get("best_seed", seed_list[0])
        tie_idx = seed_list.index(best_seed) if best_seed in seed_list else 0
        return votes[tie_idx]

    model = load_ppo_model(str(artifact["primary_path"]))
    action, _ = model.predict(obs, action_masks=mask, deterministic=True)
    return int(np.asarray(action).item())


def _predict_mc_qtable(qtable_path: Path, env: SurviveAkhirBulanEnv, obs: np.ndarray) -> int:
    q_table = load_mc_qtable(str(qtable_path))
    ok = valid_actions(env)
    state_idx = _DISCRETIZER(obs)
    return int(ok[np.argmax(q_table[state_idx, ok])])


def predict_action_with_meta(
    policy_type: str,
    env: SurviveAkhirBulanEnv,
    obs: np.ndarray,
    model_path: str | Path | None = None,
    qtable_path: str | Path | None = None,
    experiment_id: str = "auto",
    seed_choice: str | int = "best",
    enable_events: bool = False,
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
        ppo_art = resolve_model_artifact(
            "ppo",
            experiment_id=experiment_id,
            seed_choice=seed_choice,
            enable_events=enable_events,
            explicit_path=model_path,
        )
        if ppo_art["available"] and ppo_art["primary_path"] is not None:
            try:
                return _predict_ppo_artifact(ppo_art, env, obs), "ppo", None
            except Exception as exc:
                reason = f"Gagal memuat MaskablePPO ({exc}); beralih sementara."
        else:
            reason = str(ppo_art["reason"] or "Bobot MaskablePPO belum ditemukan; beralih sementara.")

        mc_art = resolve_model_artifact(
            "mc",
            experiment_id="auto",
            seed_choice="best",
            enable_events=enable_events,
            explicit_path=qtable_path,
        )
        if mc_art["available"] and mc_art["primary_path"] is not None:
            try:
                action = _predict_mc_qtable(mc_art["primary_path"], env, obs)
                return action, "mc", f"{reason} Menggunakan MonteCarlo ({mc_art['label']})."
            except Exception:
                pass

        return rule_pace_gizi(obs), "rule", f"{reason} Menggunakan Rule Pace-Gizi."

    if policy_type == "mc":
        mc_art = resolve_model_artifact(
            "mc",
            experiment_id=experiment_id,
            seed_choice=seed_choice,
            enable_events=enable_events,
            explicit_path=qtable_path,
        )
        if mc_art["available"] and mc_art["primary_path"] is not None:
            try:
                return _predict_mc_qtable(mc_art["primary_path"], env, obs), "mc", None
            except Exception as exc:
                return (
                    rule_pace_gizi(obs),
                    "rule",
                    f"Gagal memuat Q-table Monte-Carlo ({exc}); menggunakan Rule Pace-Gizi.",
                )
        return (
            rule_pace_gizi(obs),
            "rule",
            str(mc_art["reason"] or "Berkas Q-table Monte-Carlo belum tersedia; menggunakan Rule Pace-Gizi."),
        )

    raise ValueError(f"Policy type tidak dikenal untuk inferensi otomatis: {policy_type}")


def predict_action(
    policy_type: str,
    env: SurviveAkhirBulanEnv,
    obs: np.ndarray,
    model_path: str | Path | None = None,
    qtable_path: str | Path | None = None,
    experiment_id: str = "auto",
    seed_choice: str | int = "best",
    enable_events: bool = False,
) -> int:
    """Unified policy-agnostic prediction signature for Streamlit views and tests."""
    action, _, _ = predict_action_with_meta(
        policy_type=policy_type,
        env=env,
        obs=obs,
        model_path=model_path,
        qtable_path=qtable_path,
        experiment_id=experiment_id,
        seed_choice=seed_choice,
        enable_events=enable_events,
    )
    return action
