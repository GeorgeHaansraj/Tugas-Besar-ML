"""
Streamlit entry point for Survive Akhir Bulan: Interactive RL Meal-Budget Simulator.

Run from repository root:
    streamlit run src/app.py
"""
from __future__ import annotations

import streamlit as st

try:
    from src.ui.sidebar import render_sidebar
    from src.ui.simulator_view import render_simulator_view
    from src.ui.styles import PALETTE, inject_styles
except ImportError:
    from ui.sidebar import render_sidebar
    from ui.simulator_view import render_simulator_view
    from ui.styles import PALETTE, inject_styles


def _render_pending_tab(title: str, detail: str) -> None:
    st.markdown(
        f"""
        <div class="fnb-card" style="padding:24px;">
            <div style="font-size:18px;font-weight:700;color:{PALETTE['text']};">{title}</div>
            <div style="font-size:14px;color:{PALETTE['text_muted']};margin-top:6px;line-height:20px;">
                {detail}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="Survive Akhir Bulan: Simulator Budget Makan",
        page_icon="🍱",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_styles()

    st.markdown(
        f"""
        <div style="margin-bottom:14px;">
            <h1 style="margin:0;font-size:28px;line-height:36px;font-weight:700;letter-spacing:-0.01em;color:{PALETTE['text']};">
                Survive Akhir Bulan
            </h1>
            <p style="margin:4px 0 0 0;font-size:14px;line-height:20px;color:{PALETTE['text_muted']};">
                Simulator anggaran makan 30 hari berbasis Reinforcement Learning dan katalog menu Indonesia.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    state = render_sidebar()

    tab_sim, tab_analytics, tab_bench, tab_catalog = st.tabs(
        [
            "Live Simulator",
            "Analitik & Log Bulanan",
            "Benchmark RL vs Baseline",
            "Katalog Menu",
        ]
    )

    with tab_sim:
        render_simulator_view(state)

    with tab_analytics:
        try:
            from src.ui.analytics_view import render_analytics_view
        except ImportError:
            try:
                from ui.analytics_view import render_analytics_view
            except ImportError:
                render_analytics_view = None

        if render_analytics_view is not None:
            render_analytics_view(state)
        else:
            _render_pending_tab(
                "Analitik & Log Bulanan (Phase 4)",
                "Tampilan grafik distribusi tier, pengeluaran harian, dan unduh CSV disiapkan pada Phase 4. "
                "Ringkasan akhir bulan dan tabel log harian sudah tersedia di tab Live Simulator.",
            )

    with tab_bench:
        try:
            from src.ui.benchmark_view import render_benchmark_view
        except ImportError:
            try:
                from ui.benchmark_view import render_benchmark_view
            except ImportError:
                render_benchmark_view = None

        if render_benchmark_view is not None:
            render_benchmark_view()
        else:
            _render_pending_tab(
                "Benchmark RL vs Baseline (Phase 4)",
                "Grafik dan tabel perbandingan MaskablePPO melawan strategi baseline dari models/results.json disiapkan pada Phase 4.",
            )

    with tab_catalog:
        try:
            from src.ui.catalog_view import render_catalog_view
        except ImportError:
            try:
                from ui.catalog_view import render_catalog_view
            except ImportError:
                render_catalog_view = None

        if render_catalog_view is not None:
            render_catalog_view()
        else:
            _render_pending_tab(
                "Penjelajah Katalog Menu (Phase 4)",
                "Pencarian dan filter 331 menu di data/menu_catalog_clean.csv disiapkan pada Phase 4.",
            )


if __name__ == "__main__":
    main()
