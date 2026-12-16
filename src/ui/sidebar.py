"""
Sidebar configuration controls and st.session_state episode synchronization.
"""
from __future__ import annotations

import streamlit as st

try:
    from src.backend import (
        POLICY_LABELS,
        SimulationConfig,
        SimulationState,
        create_simulation,
        discover_experiments,
    )
    from src.backend._env_compat import EVAL_SEED0
    from src.ui.styles import fmt_idr
except ImportError:
    from backend import (
        POLICY_LABELS,
        SimulationConfig,
        SimulationState,
        create_simulation,
        discover_experiments,
    )
    from backend._env_compat import EVAL_SEED0
    from ui.styles import fmt_idr

STATE_KEY = "survive_sim_state"

_MEAL_MODE_OPTIONS = {
    "3x sehari (Pagi, Siang, Malam: 90 langkah)": 3,
    "2x sehari (Pagi & Malam: 60 langkah)": 2,
}

_SEED_LABELS = {
    "best": "Seed Terbaik (Otomatis)",
    "ensemble": "Ensemble Majority Voting (3 Seed)",
    "0": "Seed 0",
    "1": "Seed 1",
    "2": "Seed 2",
}


def _config_signature(cfg: SimulationConfig) -> tuple:
    return (
        cfg.policy_type,
        cfg.experiment_id,
        str(cfg.seed_choice),
        float(cfg.budget_awal),
        float(cfg.target_gizi_min),
        int(cfg.meals_per_day),
        float(cfg.gizi_awal),
        bool(cfg.enable_events),
        bool(cfg.exclude_raw),
        int(cfg.seed),
    )


def render_sidebar() -> SimulationState:
    """Render simulation inputs in the sidebar and keep st.session_state synced."""
    all_exps = discover_experiments()

    with st.sidebar:
        st.markdown("### Pengaturan Simulasi")
        st.caption("Atur uang saku bulanan, target kesehatan, dan pola makan sebelum memulai simulasi.")

        policy_keys = list(POLICY_LABELS.keys())
        policy_type = st.selectbox(
            "Strategi / Agen Pengambil Keputusan",
            options=policy_keys,
            index=0,
            format_func=lambda k: POLICY_LABELS[k],
            key="sb_policy_type",
        )

        experiment_id = "auto"
        seed_choice = "best"
        if policy_type in ("ppo", "mc"):
            matching = [e for e in all_exps if e["algo"] == policy_type and e["seed_files"]]
            exp_labels: dict[str, str] = {"auto": "Otomatis (Terbaik sesuai Event)"}
            for exp in matching:
                rl = exp.get("rl_mean") or {}
                surv_pct = float(rl.get("survive", 0.0)) * 100.0
                ret_val = float(rl.get("return", 0.0))
                exp_labels[exp["exp_id"]] = f"{exp['label']} (Survive {surv_pct:.1f}% • Ret {ret_val:.2f})"

            exp_keys = list(exp_labels.keys())
            if st.session_state.get("sb_experiment_id") not in exp_keys:
                st.session_state["sb_experiment_id"] = "auto"

            experiment_id = st.selectbox(
                "Varian Model Eksperimen",
                options=exp_keys,
                format_func=lambda k: exp_labels[k],
                key="sb_experiment_id",
                help="Pilih hasil eksperimen tertentu dari folder models/ atau biarkan Otomatis menyesuaikan status Event.",
            )

            seed_options = ["best", "ensemble", "0", "1", "2"] if policy_type == "ppo" else ["best", "0", "1", "2"]
            if st.session_state.get("sb_seed_choice") not in seed_options:
                st.session_state["sb_seed_choice"] = "best"

            seed_choice = st.selectbox(
                "Mode Seed Model",
                options=seed_options,
                format_func=lambda k: _SEED_LABELS.get(k, f"Seed {k}"),
                key="sb_seed_choice",
                help="Seed Terbaik memilih seed dengan return evaluasi tertinggi; Ensemble menggabungkan 3 seed via majority voting.",
            )

        st.markdown("#### Parameter Utama (MVP)")

        budget_awal = st.slider(
            "Total Uang Saku Bulanan (Rp)",
            min_value=500_000,
            max_value=2_500_000,
            value=1_300_000,
            step=50_000,
            key="sb_budget_awal",
        )
        st.caption(f"Anggaran awal: **{fmt_idr(budget_awal)}** (~{fmt_idr(budget_awal / 30)}/hari)")

        target_gizi_min = st.slider(
            "Target Kesehatan Minimum",
            min_value=50,
            max_value=90,
            value=70,
            step=5,
            key="sb_target_gizi_min",
            help="Ambang kelulusan skor kesehatan di akhir bulan (juga tampil sebagai garis target grafik).",
        )

        meal_label = st.radio(
            "Pola Makan Harian",
            options=list(_MEAL_MODE_OPTIONS.keys()),
            index=0,
            key="sb_meal_mode",
        )
        meals_per_day = _MEAL_MODE_OPTIONS[meal_label]

        gizi_awal = st.slider(
            "Skor Gizi Awal",
            min_value=30,
            max_value=100,
            value=70,
            step=5,
            key="sb_gizi_awal",
        )

        with st.expander("Pengaturan Lanjutan (Pendukung)", expanded=False):
            seed = int(
                st.number_input(
                    "Random Seed",
                    min_value=0,
                    max_value=999_999,
                    value=EVAL_SEED0,
                    step=1,
                    key="sb_seed",
                    help="Menjaga urutan menu acak tetap sama untuk kebutuhan demo.",
                )
            )
            enable_events = st.checkbox(
                "Aktifkan Event Acak Tengah Bulan",
                value=False,
                key="sb_enable_events",
                help="Simulasi kiriman uang tambahan (hari 10-20) dan pengeluaran mendadak harian (5%).",
            )
            exclude_raw = st.checkbox(
                "Saring Kata Bahan Mentah (Legacy)",
                value=False,
                key="sb_exclude_raw",
                help="Opsi kompatibilitas tambahan; katalog v4 pada data/menu_catalog_clean.csv sudah disaring bersih.",
            )

        config = SimulationConfig(
            policy_type=policy_type,
            budget_awal=float(budget_awal),
            target_gizi_min=float(target_gizi_min),
            meals_per_day=int(meals_per_day),
            gizi_awal=float(gizi_awal),
            enable_events=bool(enable_events),
            exclude_raw=bool(exclude_raw),
            seed=seed,
            experiment_id=experiment_id,
            seed_choice=str(seed_choice),
        )

        reset_clicked = st.button(
            "Reset / Mulai Episode Baru",
            width="stretch",
            key="sb_reset_sim",
        )

        existing: SimulationState | None = st.session_state.get(STATE_KEY)
        if (
            existing is None
            or reset_clicked
            or _config_signature(existing.config) != _config_signature(config)
        ):
            existing = create_simulation(config)
            st.session_state[STATE_KEY] = existing

        if existing.fallback_notice:
            st.info(existing.fallback_notice)

        st.markdown("---")
        st.caption("Katalog: `data/menu_catalog_clean.csv` (331 menu)")
        if existing.resolved_model_label:
            st.caption(f"Model aktif: `{existing.resolved_model_label}`")

    return st.session_state[STATE_KEY]
