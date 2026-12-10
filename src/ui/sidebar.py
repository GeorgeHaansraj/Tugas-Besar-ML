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
        get_policy_availability,
    )
    from src.train import EVAL_SEED0
except ImportError:
    from backend import (
        POLICY_LABELS,
        SimulationConfig,
        SimulationState,
        create_simulation,
        get_policy_availability,
    )
    from train import EVAL_SEED0

STATE_KEY = "survive_sim_state"

_MEAL_MODE_OPTIONS = {
    "3x sehari (Pagi, Siang, Malam: 90 langkah)": 3,
    "2x sehari (Pagi & Malam: 60 langkah)": 2,
}


def _config_signature(cfg: SimulationConfig) -> tuple:
    return (
        cfg.policy_type,
        float(cfg.budget_awal),
        float(cfg.target_gizi_min),
        int(cfg.meals_per_day),
        float(cfg.gizi_awal),
        bool(cfg.enable_events),
        bool(cfg.exclude_raw),
        int(cfg.seed),
    )


def _format_idr(value: float) -> str:
    return f"Rp{value:,.0f}".replace(",", ".")


def render_sidebar() -> SimulationState:
    """Render simulation inputs in the sidebar and keep st.session_state synced."""
    availability = get_policy_availability()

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

        if not availability[policy_type]["available"]:
            st.info(
                f"{availability[policy_type]['reason']} "
                "Simulasi akan otomatis memakai Rule Pace-Gizi sebagai cadangan."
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
        st.caption(f"Anggaran awal: **{_format_idr(budget_awal)}** (~{_format_idr(budget_awal / 30)}/hari)")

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
                "Saring Kata Bahan Mentah",
                value=False,
                key="sb_exclude_raw",
                help="Filter pengaman tambahan (katalog v4 sudah bersih secara bawaan).",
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
            st.session_state[STATE_KEY] = create_simulation(config)

        st.markdown("---")
        st.caption("Katalog: `data/menu_catalog_clean.csv` (331 menu)")

    return st.session_state[STATE_KEY]
