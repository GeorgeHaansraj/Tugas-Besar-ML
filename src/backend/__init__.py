"""Backend adapter layer bridging Streamlit UI with SurviveAkhirBulanEnv and RL models."""
from __future__ import annotations

from .inference import (
    DEFAULT_MODEL_CANDIDATES,
    DEFAULT_QTABLE_CANDIDATES,
    POLICY_LABELS,
    get_policy_availability,
    load_mc_qtable,
    load_ppo_model,
    predict_action,
    predict_action_with_meta,
    rule_pace_gizi,
)
from .simulator import (
    SimulationConfig,
    SimulationState,
    build_end_summary,
    create_simulation,
    daily_dataframe,
    get_today_slots,
    history_dataframe,
    load_benchmark_results,
    load_catalog_df,
    run_full_month,
    slot_label,
    step_day,
    step_once,
)

__all__ = [
    "DEFAULT_MODEL_CANDIDATES",
    "DEFAULT_QTABLE_CANDIDATES",
    "POLICY_LABELS",
    "SimulationConfig",
    "SimulationState",
    "build_end_summary",
    "create_simulation",
    "daily_dataframe",
    "get_policy_availability",
    "get_today_slots",
    "history_dataframe",
    "load_benchmark_results",
    "load_catalog_df",
    "load_mc_qtable",
    "load_ppo_model",
    "predict_action",
    "predict_action_with_meta",
    "rule_pace_gizi",
    "run_full_month",
    "slot_label",
    "step_day",
    "step_once",
]
