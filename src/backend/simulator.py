"""
Episode state manager, step runner, and summary/history/benchmark builders for Streamlit UI.

All simulation physics (budget updates, menu sampling, health delta, action masks,
random events, termination) are delegated strictly to SurviveAkhirBulanEnv.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import streamlit as st

try:
    from src.backend._env_compat import EVAL_SEED0, REPO_ROOT, EnvConfig, SurviveAkhirBulanEnv
    from src.backend.inference import (
        MODELS_DIR,
        discover_experiments,
        get_policy_availability,
        predict_action_with_meta,
    )
except ImportError:
    from backend._env_compat import EVAL_SEED0, REPO_ROOT, EnvConfig, SurviveAkhirBulanEnv
    from backend.inference import (
        MODELS_DIR,
        discover_experiments,
        get_policy_availability,
        predict_action_with_meta,
    )

DEFAULT_CATALOG_PATH = REPO_ROOT / "data" / "menu_catalog_clean.csv"
DEFAULT_RESULTS_PATH = REPO_ROOT / "models" / "results.json"
RAW_PATTERN = r"segar|mentah|bungkil|minyak|lemak|tepung"

HISTORY_COLUMNS = [
    "step",
    "day",
    "slot",
    "slot_label",
    "policy_used",
    "tier_requested",
    "tier_used",
    "tier_name",
    "downgraded",
    "skipped",
    "menu_id",
    "name",
    "calories",
    "proteins",
    "fat",
    "carbohydrate",
    "paired_with_rice",
    "nutrition_score",
    "price",
    "health_delta",
    "reward",
    "saldo_before",
    "saldo",
    "gizi_before",
    "gizi",
    "streak_darurat",
    "pace",
    "event_kiriman",
    "event_pengeluaran",
    "end_reason",
]


@dataclass
class SimulationConfig:
    """User-configurable parameters from the Streamlit sidebar."""

    policy_type: str = "ppo"
    budget_awal: float = 1_300_000.0
    target_gizi_min: float = 70.0
    meals_per_day: int = 3
    gizi_awal: float = 70.0
    gizi_aman: float = 50.0
    enable_events: bool = False
    exclude_raw: bool = False
    seed: int = EVAL_SEED0
    n_days: int = 30
    experiment_id: str = "auto"
    seed_choice: str = "best"
    catalog_path: Optional[str] = None
    model_path: Optional[str] = None
    qtable_path: Optional[str] = None


@dataclass
class SimulationState:
    """Mutable episode container stored inside st.session_state."""

    config: SimulationConfig
    env: SurviveAkhirBulanEnv
    obs: np.ndarray
    done: bool = False
    history: list[dict] = field(default_factory=list)
    last_info: dict = field(default_factory=dict)
    total_reward: float = 0.0
    effective_policy: str = "ppo"
    fallback_notice: Optional[str] = None
    model_compatibility_note: Optional[str] = None
    resolved_experiment: Optional[str] = None
    resolved_model_label: Optional[str] = None
    trained_events: Optional[bool] = None


def slot_label(slot: int, meals_per_day: int) -> str:
    """Map 1-based meal slot index to human-readable Indonesian meal label."""
    if meals_per_day == 2:
        return {1: "Pagi", 2: "Malam"}.get(slot, f"Makan {slot}")
    if meals_per_day == 3:
        return {1: "Pagi", 2: "Siang", 3: "Malam"}.get(slot, f"Makan {slot}")
    return f"Makan {slot}"


def create_simulation(config: SimulationConfig) -> SimulationState:
    """Initialize a fresh SurviveAkhirBulanEnv episode matching sidebar config."""
    if config.meals_per_day not in (2, 3):
        raise ValueError(f"meals_per_day harus 2 atau 3, diterima: {config.meals_per_day}")

    catalog_path = config.catalog_path or str(DEFAULT_CATALOG_PATH)
    env_cfg = EnvConfig(
        catalog_path=catalog_path,
        exclude_name_pattern=RAW_PATTERN if config.exclude_raw else None,
        n_days=config.n_days,
        meals_per_day=config.meals_per_day,
        gizi_awal=float(config.gizi_awal),
        gizi_aman=float(config.gizi_aman),
        enable_events=config.enable_events,
    )
    env = SurviveAkhirBulanEnv(env_cfg)
    obs, info = env.reset(
        seed=int(config.seed),
        options={
            "budget": float(config.budget_awal),
            "gizi_awal": float(config.gizi_awal),
        },
    )

    fallback_notice: Optional[str] = None
    effective_policy = config.policy_type
    availability = get_policy_availability(
        model_path=config.model_path,
        qtable_path=config.qtable_path,
        experiment_id=config.experiment_id if config.policy_type == "ppo" else "auto",
        mc_experiment_id=config.experiment_id if config.policy_type == "mc" else "auto",
        seed_choice=config.seed_choice,
        enable_events=config.enable_events,
    )

    resolved_experiment: Optional[str] = None
    resolved_model_label: Optional[str] = None
    trained_events: Optional[bool] = None

    if config.policy_type in ("ppo", "mc"):
        pol_meta = availability[config.policy_type]
        if not pol_meta["available"]:
            reason = pol_meta["reason"]
            if config.policy_type == "ppo" and availability["mc"]["available"]:
                effective_policy = "mc"
                fallback_notice = f"{reason} Menggunakan fallback Monte-Carlo Tabular."
                resolved_experiment = availability["mc"].get("experiment_id")
                resolved_model_label = availability["mc"].get("label")
                trained_events = availability["mc"].get("trained_events")
            else:
                effective_policy = "rule"
                fallback_notice = f"{reason} Menggunakan fallback Rule Pace-Gizi."
                resolved_model_label = "Rule Pace-Gizi (Fallback)"
        else:
            resolved_experiment = pol_meta.get("experiment_id")
            resolved_model_label = pol_meta.get("label")
            trained_events = pol_meta.get("trained_events")

    compatibility_note: Optional[str] = None
    if config.policy_type in ("ppo", "mc") and config.meals_per_day == 2:
        compatibility_note = (
            "Model RL terlatih pada skenario standar 3x makan/hari (90 langkah). "
            "Dalam mode 2x makan/hari (60 langkah), simulasi tetap berjalan di EnvConfig(meals_per_day=2) "
            "dengan penyesuaian aksi otomatis."
        )

    return SimulationState(
        config=config,
        env=env,
        obs=obs,
        done=False,
        history=[],
        last_info=info,
        total_reward=0.0,
        effective_policy=effective_policy,
        fallback_notice=fallback_notice,
        model_compatibility_note=compatibility_note,
        resolved_experiment=resolved_experiment,
        resolved_model_label=resolved_model_label,
        trained_events=trained_events,
    )


def step_once(state: SimulationState, manual_action: Optional[int] = None) -> SimulationState:
    """Advance the simulation by 1 meal step (idempotent once terminated)."""
    if state.done:
        return state

    cfg = state.config
    if manual_action is not None:
        action = int(manual_action)
        if action not in (0, 1, 2):
            raise ValueError(f"Aksi manual harus 0, 1, atau 2, diterima: {action}")
        eff_policy = "manual"
        fallback_reason = None
    elif cfg.policy_type == "manual":
        raise ValueError("Mode Manual Play memerlukan pilihan tier (0, 1, atau 2).")
    else:
        action, eff_policy, fallback_reason = predict_action_with_meta(
            policy_type=cfg.policy_type,
            env=state.env,
            obs=state.obs,
            model_path=cfg.model_path,
            qtable_path=cfg.qtable_path,
            experiment_id=cfg.experiment_id,
            seed_choice=cfg.seed_choice,
            enable_events=cfg.enable_events,
        )

    saldo_before = float(state.env.saldo)
    gizi_before = float(state.env.gizi)

    next_obs, reward, terminated, truncated, info = state.env.step(action)

    skipped = bool(info["skipped"])
    tier_req = info.get("tier_requested")
    tier_used = info.get("tier_used")
    downgraded = bool(
        not skipped
        and tier_used is not None
        and tier_req is not None
        and int(tier_used) < int(tier_req)
    )
    event = info.get("event") or {}

    row = {
        "step": int(state.env.t),
        "day": int(info["day"]),
        "slot": int(info["slot"]),
        "slot_label": slot_label(int(info["slot"]), cfg.meals_per_day),
        "policy_used": eff_policy,
        "tier_requested": int(tier_req) if tier_req is not None else action,
        "tier_used": int(tier_used) if tier_used is not None else None,
        "tier_name": "Puasa" if skipped else str(info.get("tier_name") or ""),
        "downgraded": downgraded,
        "skipped": skipped,
        "menu_id": info.get("menu_id"),
        "name": "Puasa (Saldo tidak cukup)" if skipped else str(info.get("name") or ""),
        "calories": 0.0 if skipped else float(info["calories"]),
        "proteins": 0.0 if skipped else float(info["proteins"]),
        "fat": 0.0 if skipped else float(info["fat"]),
        "carbohydrate": 0.0 if skipped else float(info["carbohydrate"]),
        "paired_with_rice": False if skipped else bool(info["paired_with_rice"]),
        "nutrition_score": 0.0 if skipped else float(info["nutrition_score"]),
        "price": float(info["price"]),
        "health_delta": float(info["health_delta"]),
        "reward": float(reward),
        "saldo_before": saldo_before,
        "saldo": float(info["saldo"]),
        "gizi_before": gizi_before,
        "gizi": float(info["gizi"]),
        "streak_darurat": int(state.env.streak_darurat),
        "pace": float(next_obs[4]),
        "event_kiriman": float(event.get("kiriman", 0.0)),
        "event_pengeluaran": float(event.get("pengeluaran", 0.0)),
        "end_reason": info.get("end_reason"),
    }

    state.obs = next_obs
    state.done = bool(terminated or truncated)
    state.last_info = info
    state.total_reward += float(reward)
    state.effective_policy = eff_policy
    if fallback_reason:
        state.fallback_notice = fallback_reason
    state.history.append(row)
    return state


def step_day(state: SimulationState) -> SimulationState:
    """Advance to the end of the current day (remaining meal slots for that day)."""
    if state.done:
        return state
    if state.config.policy_type == "manual":
        raise ValueError("step_day hanya tersedia untuk mode otomatis (non-manual).")

    meals_per_day = state.config.meals_per_day
    remaining_today = meals_per_day - (state.env.t % meals_per_day)
    for _ in range(remaining_today):
        if state.done:
            break
        step_once(state)
    return state


def run_full_month(state: SimulationState) -> SimulationState:
    """Run the simulation until episode termination (30 days or gizi <= 0)."""
    if state.config.policy_type == "manual":
        raise ValueError("run_full_month hanya tersedia untuk mode otomatis (non-manual).")

    max_guard = state.env.total_steps + 5
    steps = 0
    while not state.done and steps < max_guard:
        step_once(state)
        steps += 1
    return state


def history_dataframe(state: SimulationState) -> pd.DataFrame:
    """Build a structured Pandas DataFrame from step history."""
    if not state.history:
        return pd.DataFrame(columns=HISTORY_COLUMNS)
    return pd.DataFrame(state.history, columns=HISTORY_COLUMNS)


def daily_dataframe(state: SimulationState) -> pd.DataFrame:
    """Aggregate step history per day for daily charts and analytics."""
    df = history_dataframe(state)
    if df.empty:
        return pd.DataFrame(
            columns=[
                "day",
                "total_spent",
                "net_health_delta",
                "total_calories",
                "total_proteins",
                "total_fat",
                "total_carbohydrate",
                "saldo_end",
                "gizi_end",
                "darurat_count",
                "warteg_count",
                "sultan_count",
                "puasa_count",
                "event_kiriman",
                "event_pengeluaran",
            ]
        )

    rows = []
    for day, grp in df.groupby("day", sort=True):
        rows.append(
            {
                "day": int(day),
                "total_spent": float(grp["price"].sum()),
                "net_health_delta": float(grp["health_delta"].sum()),
                "total_calories": float(grp["calories"].sum()),
                "total_proteins": float(grp["proteins"].sum()),
                "total_fat": float(grp["fat"].sum()),
                "total_carbohydrate": float(grp["carbohydrate"].sum()),
                "saldo_end": float(grp["saldo"].iloc[-1]),
                "gizi_end": float(grp["gizi"].iloc[-1]),
                "darurat_count": int((~grp["skipped"] & (grp["tier_used"] == 0)).sum()),
                "warteg_count": int((~grp["skipped"] & (grp["tier_used"] == 1)).sum()),
                "sultan_count": int((~grp["skipped"] & (grp["tier_used"] == 2)).sum()),
                "puasa_count": int(grp["skipped"].sum()),
                "event_kiriman": float(grp["event_kiriman"].sum()),
                "event_pengeluaran": float(grp["event_pengeluaran"].sum()),
            }
        )
    return pd.DataFrame(rows)


def get_today_slots(state: SimulationState) -> list[dict]:
    """Return meal slots for the current active day (or latest completed day)."""
    meals_per_day = state.config.meals_per_day
    if not state.history:
        display_day = 1
    elif state.done or (state.env.t % meals_per_day == 0):
        display_day = int(state.history[-1]["day"])
    else:
        display_day = state.env.t // meals_per_day + 1

    day_rows = {int(r["slot"]): r for r in state.history if int(r["day"]) == display_day}
    slots = []
    for slot_idx in range(1, meals_per_day + 1):
        label = slot_label(slot_idx, meals_per_day)
        if slot_idx in day_rows:
            slots.append({"day": display_day, "slot": slot_idx, "slot_label": label, "pending": False, **day_rows[slot_idx]})
        else:
            slots.append(
                {
                    "day": display_day,
                    "slot": slot_idx,
                    "slot_label": label,
                    "pending": True,
                    "name": "Menunggu waktu makan",
                    "tier_name": "Belum dipilih",
                    "tier_used": None,
                    "skipped": False,
                    "price": 0.0,
                    "calories": 0.0,
                    "proteins": 0.0,
                    "fat": 0.0,
                    "carbohydrate": 0.0,
                    "health_delta": 0.0,
                }
            )
    return slots


def build_end_summary(state: SimulationState) -> dict:
    """Compute end-of-month (or current progress) summary metrics and graduation status."""
    df = history_dataframe(state)
    end_reason = state.last_info.get("end_reason") if state.done else None
    gizi_akhir = float(state.env.gizi)
    target = float(state.config.target_gizi_min)

    if end_reason == "sakit" or gizi_akhir <= 0.0:
        graduation_status = "sakit"
        status_label = "Perlu Perhatian: Skor Kesehatan Habis (Sakit)"
        status_tone = "error"
        recommendation = (
            "Saldo habis atau porsi darurat beruntun menurunkan skor gizi sampai 0. "
            "Coba naikkan modal awal, gunakan pola makan 2x sehari saat dana ketat, atau pilih Mode Warteg lebih awal."
        )
    elif state.done and gizi_akhir >= target:
        graduation_status = "lulus"
        status_label = "Lulus: Survive Akhir Bulan & Target Kesehatan Tercapai"
        status_tone = "success"
        recommendation = (
            f"Strategi makan berhasil menjaga skor kesehatan di {gizi_akhir:.0f}/100 "
            f"(target {target:.0f}) dengan sisa saldo Rp{state.env.saldo:,.0f}."
        )
    elif state.done:
        graduation_status = "bertahan_bawah_target"
        status_label = "Bertahan 30 Hari (Skor Kesehatan di Bawah Target)"
        status_tone = "warning"
        recommendation = (
            f"Berhasil bertahan sampai hari ke-30, namun skor gizi ({gizi_akhir:.0f}) masih di bawah target ({target:.0f}). "
            "Sisipkan lebih banyak porsi Mode Warteg atau Mode Sehat saat pace anggaran surplus."
        )
    else:
        graduation_status = "berjalan"
        status_label = "Simulasi Sedang Berjalan"
        status_tone = "info"
        recommendation = "Lanjutkan simulasi hingga akhir bulan untuk melihat status kelulusan."

    if df.empty:
        darurat_days = warteg_days = sultan_days = puasa_days = 0
        total_kiriman = total_pengeluaran = 0.0
        days_completed = 0
    else:
        darurat_days = int(df.loc[(~df["skipped"]) & (df["tier_used"] == 0), "day"].nunique())
        warteg_days = int(df.loc[(~df["skipped"]) & (df["tier_used"] == 1), "day"].nunique())
        sultan_days = int(df.loc[(~df["skipped"]) & (df["tier_used"] == 2), "day"].nunique())
        puasa_days = int(df.loc[df["skipped"], "day"].nunique())
        total_kiriman = float(df["event_kiriman"].sum())
        total_pengeluaran = float(df["event_pengeluaran"].sum())
        days_completed = int(df["day"].max())

    env_summary = state.env.episode_summary()
    return {
        "done": state.done,
        "end_reason": end_reason,
        "graduation_status": graduation_status,
        "status_label": status_label,
        "status_tone": status_tone,
        "recommendation": recommendation,
        "days_completed": days_completed,
        "steps_completed": int(state.env.t),
        "total_steps": int(state.env.total_steps),
        "budget_awal": float(env_summary["budget_awal"]),
        "total_spent": float(env_summary["total_spent"]),
        "sisa_uang": float(env_summary["sisa_uang"]),
        "gizi_akhir": gizi_akhir,
        "target_gizi_min": target,
        "n_skip": int(env_summary["n_skip"]),
        "tier_counts": {
            "darurat": int(state.env.tier_counts[0]),
            "warteg": int(state.env.tier_counts[1]),
            "sultan": int(state.env.tier_counts[2]),
            "puasa": int(state.env.n_skip),
        },
        "tier_days": {
            "darurat": darurat_days,
            "warteg": warteg_days,
            "sultan": sultan_days,
            "puasa": puasa_days,
        },
        "avg_calories": float(env_summary["avg_calories"]),
        "avg_proteins": float(env_summary["avg_proteins"]),
        "avg_fat": float(env_summary["avg_fat"]),
        "avg_carbohydrate": float(env_summary["avg_carbohydrate"]),
        "total_reward": float(state.total_reward),
        "total_kiriman": total_kiriman,
        "total_pengeluaran_mendadak": total_pengeluaran,
    }


@st.cache_data(show_spinner=False)
def load_catalog_df(exclude_raw: bool = False, catalog_path: str | None = None) -> pd.DataFrame:
    """Load cleaned menu catalog CSV for catalog explorer view; return empty DataFrame if unreadable."""
    path = Path(catalog_path) if catalog_path else DEFAULT_CATALOG_PATH
    if not path.exists():
        return pd.DataFrame()
    try:
        df = pd.read_csv(path)
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError):
        return pd.DataFrame()
    if exclude_raw and "name" in df.columns:
        df = df[~df["name"].astype(str).str.contains(RAW_PATTERN, case=False, regex=True)]
    return df.reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_benchmark_results(results_path: str | None = None) -> Optional[dict]:
    """Load a single results.json (explicit path, root default, or first valid experiment)."""
    if results_path is not None:
        path = Path(results_path)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    for exp_id in ("ppo-pinaltyStreak-eventsOff", "ppo-eventsOff", "ppo-entCoef0.002-pinaltyStreak-eventsOn"):
        candidate = MODELS_DIR / exp_id / "results.json"
        if candidate.is_file():
            try:
                return json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                pass

    if DEFAULT_RESULTS_PATH.is_file():
        try:
            return json.loads(DEFAULT_RESULTS_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    for exp in discover_experiments():
        if exp["results"] is not None:
            return exp["results"]
    return None


@st.cache_data(show_spinner=False)
def load_all_experiments_benchmark(models_dir: str | None = None) -> dict:
    """Load and summarize all tracked experiment results.json folders under models/."""
    exps = [e for e in discover_experiments(models_dir) if e["results"] is not None]
    summary_rows: list[dict] = []
    by_id: dict[str, dict] = {}

    for exp in exps:
        rl = exp["rl_mean"]
        rl_std = exp["rl_std"]
        rule = exp["rule_pace_gizi"]
        args = exp["args"]
        algo_code = exp["algo"]
        algo_group = (
            "Monte-Carlo Tabular"
            if algo_code == "mc"
            else ("Deep PPO [64, 64]" if exp["net_arch"] == "[64, 64]" else "MaskablePPO [64]")
        )
        rl_ret = float(rl.get("return", 0.0))
        rule_ret = float(rule.get("return", 0.0))
        ent_val = exp["ent_coef"]
        ent_str = "-" if algo_code == "mc" else f"{float(ent_val):g}"

        row = {
            "exp_id": exp["exp_id"],
            "label": exp["label"],
            "algo": algo_code,
            "algo_group": algo_group,
            "net_arch": exp["net_arch"],
            "enable_events": bool(exp["events"]),
            "penalty_streak": bool(exp["penalty_streak"]),
            "ent_coef": ent_str,
            "steps_or_episodes": int(args.get("episodes") if algo_code == "mc" else (args.get("timesteps") or 600_000)),
            "n_eval": int(args.get("n_eval") or 300),
            "seeds": int(args.get("seeds") or len(exp["rl_per_seed"]) or 1),
            "survive": float(rl.get("survive", 0.0)) * 100.0,
            "return": rl_ret,
            "return_std": float(rl_std.get("return", 0.0)),
            "gizi_akhir": float(rl.get("gizi_akhir", 0.0)),
            "sisa_uang": float(rl.get("sisa_uang", 0.0)),
            "puasa": float(rl.get("puasa", 0.0)),
            "pakai_t0": float(rl.get("pakai_t0", 0.0)) * 100.0,
            "pakai_t1": float(rl.get("pakai_t1", 0.0)) * 100.0,
            "pakai_t2": float(rl.get("pakai_t2", 0.0)) * 100.0,
            "rule_return": rule_ret,
            "delta_vs_rule": rl_ret - rule_ret,
            "best_seed": int(exp["best_seed"]),
            "has_demo": bool(exp["has_demo"]),
        }
        summary_rows.append(row)
        by_id[exp["exp_id"]] = exp

    return {"experiments": exps, "by_id": by_id, "summary_rows": summary_rows}


@st.cache_data(show_spinner=False)
def load_demo_episode_text(exp_id: str, models_dir: str | None = None) -> Optional[str]:
    """Safely read demo_episode.txt for an allowlisted discovered experiment folder."""
    if not exp_id or any(sep in exp_id for sep in ("/", "\\", "..")):
        return None
    root = (Path(models_dir) if models_dir is not None else MODELS_DIR).resolve()
    valid_ids = {e["exp_id"] for e in discover_experiments(root)}
    if exp_id not in valid_ids:
        return None

    target = (root / exp_id / "demo_episode.txt").resolve()
    if target.parent.parent != root or not target.is_file():
        return None
    try:
        return target.read_text(encoding="utf-8")
    except OSError:
        return None
