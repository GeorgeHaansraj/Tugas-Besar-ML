"""
Tab 2: Monthly Analytics & Log view (MVP full meal log + supporting charts & CSV export).
"""
from __future__ import annotations

import html

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

try:
    from src.backend import (
        SimulationState,
        build_end_summary,
        daily_dataframe,
        history_dataframe,
    )
    from src.ui.components import (
        build_event_timeline_html,
        render_icon_img,
        tier_icon_name,
    )
    from src.ui.styles import MACROS, PALETTE, STATUS_TONES, TIER_STYLES, fmt_idr
except ImportError:
    from backend import (
        SimulationState,
        build_end_summary,
        daily_dataframe,
        history_dataframe,
    )
    from ui.components import (
        build_event_timeline_html,
        render_icon_img,
        tier_icon_name,
    )
    from ui.styles import MACROS, PALETTE, STATUS_TONES, TIER_STYLES, fmt_idr


def _render_tier_donut(summary: dict) -> None:
    tc = summary["tier_counts"]
    labels = ["Mode Darurat", "Mode Warteg", "Mode Sehat / Sultan", "Puasa"]
    values = [tc["darurat"], tc["warteg"], tc["sultan"], tc["puasa"]]
    colors = [
        TIER_STYLES[0]["color"],
        TIER_STYLES[1]["color"],
        TIER_STYLES[2]["color"],
        TIER_STYLES["skip"]["color"],
    ]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.62,
                sort=False,
                textinfo="percent",
                marker=dict(colors=colors, line=dict(color=PALETTE["surface"], width=2)),
                hovertemplate="%{label}: %{value} porsi (%{percent})<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title=dict(text="Distribusi Pilihan Tier", font=dict(size=15, color=PALETTE["text"])),
        height=310,
        margin=dict(l=8, r=8, t=42, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="top", y=-0.06, xanchor="center", x=0.5),
        font=dict(family="Plus Jakarta Sans, Inter, sans-serif", color=PALETTE["text"]),
    )
    st.plotly_chart(fig, width="stretch")


def _dominant_day_tier(row: pd.Series) -> tuple[object, str]:
    """Select the dominant tier key and short letter symbol for one simulated day."""
    d_cnt = int(row.get("darurat_count", 0))
    w_cnt = int(row.get("warteg_count", 0))
    s_cnt = int(row.get("sultan_count", 0))
    p_cnt = int(row.get("puasa_count", 0))
    candidates = [
        (w_cnt, 3, 1, "W"),
        (s_cnt, 2, 2, "S"),
        (d_cnt, 1, 0, "D"),
        (p_cnt, 0, "skip", "P"),
    ]
    _, _, key, symbol = max(candidates, key=lambda item: (item[0], item[1]))
    return key, symbol


def _render_monthly_tier_calendar(df_daily: pd.DataFrame, n_days: int) -> None:
    """Render 30-Day Meal Tier Grid (#5) using color + FigCraft SVG icons + short text codes."""
    st.markdown("#### Kalender Mini 30 Hari (Tier Dominan Harian)")
    day_lookup = {int(r["day"]): r for _, r in df_daily.iterrows()} if not df_daily.empty else {}

    legend_items = [
        ("D: Darurat", "tier-darurat", TIER_STYLES[0]),
        ("W: Warteg", "tier-warteg", TIER_STYLES[1]),
        ("S: Sultan", "tier-sultan", TIER_STYLES[2]),
        ("P: Puasa", "tier-puasa", TIER_STYLES["skip"]),
    ]
    legend_parts = []
    for text_lbl, icon_name, style in legend_items:
        icon_html = render_icon_img(icon_name, size=16, alt="")
        legend_parts.append(
            f'<span style="display:inline-flex;align-items:center;gap:6px;">'
            f'{icon_html}<span style="color:{style["text"]};">{html.escape(text_lbl)}</span></span>'
        )
    legend_parts.append(
        f'<span style="color:{PALETTE["text_muted"]};">- : Belum disimulasikan</span>'
    )

    cells: list[str] = []
    for day_num in range(1, int(n_days) + 1):
        row = day_lookup.get(day_num)
        if row is None:
            tip = html.escape(f"Hari {day_num}: belum disimulasikan", quote=True)
            cells.append(
                f'<div class="fnb-cal-cell" title="{tip}" '
                f'style="background:{PALETTE["surface_alt"]};color:{PALETTE["text_muted"]};">'
                f'<div style="display:flex;justify-content:space-between;font-size:11px;font-weight:700;">'
                f'<span>H{day_num}</span><span>-</span></div>'
                f'<div style="font-size:11px;">Menunggu</div></div>'
            )
            continue

        dom_key, symbol = _dominant_day_tier(row)
        style = TIER_STYLES[dom_key]
        icon_name = tier_icon_name(dom_key if isinstance(dom_key, int) else None, skipped=(dom_key == "skip"))
        icon_html = render_icon_img(icon_name, size=16, alt="") if icon_name else ""

        kiriman = float(row.get("event_kiriman", 0.0) or 0.0)
        pengeluaran = float(row.get("event_pengeluaran", 0.0) or 0.0)
        event_tag = ""
        if kiriman > 0:
            event_tag = f'<span style="font-size:10px;font-weight:700;color:{PALETTE["text"]};">+Rp</span>'
        elif pengeluaran > 0:
            event_tag = f'<span style="font-size:10px;font-weight:700;color:{PALETTE["text"]};">-Rp</span>'

        spent = float(row.get("total_spent", 0.0) or 0.0)
        net_dg = float(row.get("net_health_delta", 0.0) or 0.0)
        tip = html.escape(
            f"Hari {day_num}: {style['label']} | Belanja {fmt_idr(spent)} | Net dGizi {net_dg:+.0f}",
            quote=True,
        )
        cells.append(
            f'<div class="fnb-cal-cell" title="{tip}" '
            f'style="background:{style["bg"]};color:{style["text"]};border-color:{style["color"]};">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;font-size:11px;font-weight:700;">'
            f'<span>H{day_num}</span>{event_tag}</div>'
            f'<div style="display:flex;align-items:center;gap:6px;font-size:12px;font-weight:700;">'
            f'{icon_html}<span>{html.escape(symbol)} &bull; {net_dg:+.0f}</span></div></div>'
        )

    st.markdown(
        f'<div class="fnb-cal-legend">{"".join(legend_parts)}</div>'
        f'<div class="fnb-cal-grid">{"".join(cells)}</div>',
        unsafe_allow_html=True,
    )


def _render_daily_spending_chart(df_daily: pd.DataFrame) -> None:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=df_daily["day"],
            y=df_daily["total_spent"],
            name="Pengeluaran Harian (Rp)",
            marker_color=PALETTE["teal"],
            opacity=0.88,
            hovertemplate="Hari %{x}<br>Belanja: Rp%{y:,.0f}<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=df_daily["day"],
            y=df_daily["net_health_delta"],
            name="Perubahan Gizi Harian (dGizi)",
            mode="lines+markers",
            line=dict(color=PALETTE["primary"], width=2.4),
            marker=dict(size=5, color=PALETTE["primary"]),
            hovertemplate="Hari %{x}<br>Net dGizi: %{y:+.0f}<extra></extra>",
        ),
        secondary_y=True,
    )
    fig.add_hline(y=0, line_dash="dot", line_color=PALETTE["border"], line_width=1.2, secondary_y=True)

    fig.update_layout(
        title=dict(text="Pengeluaran Harian vs Net dGizi", font=dict(size=15, color=PALETTE["text"])),
        height=310,
        barcornerradius=6,
        margin=dict(l=10, r=10, t=42, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="center", x=0.5),
        font=dict(family="Plus Jakarta Sans, Inter, sans-serif", color=PALETTE["text"]),
    )
    fig.update_xaxes(title_text="Hari", showgrid=False, zeroline=False)
    fig.update_yaxes(
        title_text="Pengeluaran (Rp)",
        secondary_y=False,
        showgrid=True,
        gridcolor=PALETTE["border"],
        tickprefix="Rp",
        tickformat=",.0f",
    )
    fig.update_yaxes(title_text="Net dGizi", secondary_y=True, showgrid=False, zeroline=False)
    st.plotly_chart(fig, width="stretch")


def _dominant_day_tier(row: pd.Series) -> tuple[object, str]:
    """Select the dominant tier key and short letter symbol for one simulated day."""
    d_cnt = int(row.get("darurat_count", 0))
    w_cnt = int(row.get("warteg_count", 0))
    s_cnt = int(row.get("sultan_count", 0))
    p_cnt = int(row.get("puasa_count", 0))
    candidates = [
        (w_cnt, 3, 1, "W"),
        (s_cnt, 2, 2, "S"),
        (d_cnt, 1, 0, "D"),
        (p_cnt, 0, "skip", "P"),
    ]
    _, _, key, symbol = max(candidates, key=lambda item: (item[0], item[1]))
    return key, symbol


def _render_monthly_tier_calendar(df_daily: pd.DataFrame, n_days: int) -> None:
    """Render 30-Day Meal Tier Grid (#5) using color + FigCraft SVG icons + short text codes."""
    st.markdown("#### Kalender Mini 30 Hari (Tier Dominan Harian)")
    day_lookup = {int(r["day"]): r for _, r in df_daily.iterrows()} if not df_daily.empty else {}

    legend_items = [
        ("D: Darurat", "tier-darurat", TIER_STYLES[0]),
        ("W: Warteg", "tier-warteg", TIER_STYLES[1]),
        ("S: Sultan", "tier-sultan", TIER_STYLES[2]),
        ("P: Puasa", "tier-puasa", TIER_STYLES["skip"]),
    ]
    legend_parts = []
    for text_lbl, icon_name, style in legend_items:
        icon_html = render_icon_img(icon_name, size=16, alt="")
        legend_parts.append(
            f'<span style="display:inline-flex;align-items:center;gap:6px;">'
            f'{icon_html}<span style="color:{style["text"]};">{html.escape(text_lbl)}</span></span>'
        )
    legend_parts.append(
        f'<span style="color:{PALETTE["text_muted"]};">- : Belum disimulasikan</span>'
    )

    cells: list[str] = []
    for day_num in range(1, int(n_days) + 1):
        row = day_lookup.get(day_num)
        if row is None:
            tip = html.escape(f"Hari {day_num}: belum disimulasikan", quote=True)
            cells.append(
                f'<div class="fnb-cal-cell" title="{tip}" '
                f'style="background:{PALETTE["surface_alt"]};color:{PALETTE["text_muted"]};">'
                f'<div style="display:flex;justify-content:space-between;font-size:11px;font-weight:700;">'
                f'<span>H{day_num}</span><span>-</span></div>'
                f'<div style="font-size:11px;">Menunggu</div></div>'
            )
            continue

        dom_key, symbol = _dominant_day_tier(row)
        style = TIER_STYLES[dom_key]
        icon_name = tier_icon_name(dom_key if isinstance(dom_key, int) else None, skipped=(dom_key == "skip"))
        icon_html = render_icon_img(icon_name, size=16, alt="") if icon_name else ""

        kiriman = float(row.get("event_kiriman", 0.0) or 0.0)
        pengeluaran = float(row.get("event_pengeluaran", 0.0) or 0.0)
        event_tag = ""
        if kiriman > 0:
            event_tag = f'<span style="font-size:10px;font-weight:700;color:{PALETTE["text"]};">+Rp</span>'
        elif pengeluaran > 0:
            event_tag = f'<span style="font-size:10px;font-weight:700;color:{PALETTE["text"]};">-Rp</span>'

        spent = float(row.get("total_spent", 0.0) or 0.0)
        net_dg = float(row.get("net_health_delta", 0.0) or 0.0)
        tip = html.escape(
            f"Hari {day_num}: {style['label']} | Belanja {fmt_idr(spent)} | Net dGizi {net_dg:+.0f}",
            quote=True,
        )
        cells.append(
            f'<div class="fnb-cal-cell" title="{tip}" '
            f'style="background:{style["bg"]};color:{style["text"]};border-color:{style["color"]};">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;font-size:11px;font-weight:700;">'
            f'<span>H{day_num}</span>{event_tag}</div>'
            f'<div style="display:flex;align-items:center;gap:6px;font-size:12px;font-weight:700;">'
            f'{icon_html}<span>{html.escape(symbol)} &bull; {net_dg:+.0f}</span></div></div>'
        )

    st.markdown(
        f'<div class="fnb-cal-legend">{"".join(legend_parts)}</div>'
        f'<div class="fnb-cal-grid">{"".join(cells)}</div>',
        unsafe_allow_html=True,
    )


def render_analytics_view(state: SimulationState) -> None:
    """Render Tab 2: Monthly Analytics, Charts, Full Meal Log, and CSV Download."""
    df_hist = history_dataframe(state)
    if df_hist.empty:
        st.markdown(
            f"""
            <div class="fnb-card" style="text-align:center;padding:30px 20px;">
                <div style="font-size:18px;font-weight:700;color:{PALETTE['text']};">
                    Belum ada data analitik bulanan
                </div>
                <div style="font-size:14px;color:{PALETTE['text_muted']};margin-top:6px;">
                    Jalankan simulasi di tab <strong>Live Simulator</strong> terlebih dahulu untuk melihat
                    grafik pengeluaran, distribusi tier, dan log lengkap harian.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    summary = build_end_summary(state)
    bg, fg = STATUS_TONES.get(summary["status_tone"], (PALETTE["surface"], PALETTE["text"]))

    st.markdown(
        f'<div class="fnb-card" style="background:{bg};border-radius:24px;">'
        f'<div style="font-size:12px;font-weight:700;letter-spacing:0.04em;color:{fg};text-transform:uppercase;">'
        f'Status Analitik Bulan Ini ({summary["days_completed"]} dari {state.config.n_days} Hari)</div>'
        f'<div style="font-size:22px;font-weight:700;color:{PALETTE["text"]};margin-top:4px;">'
        f'{html.escape(summary["status_label"])}</div>'
        f'<div style="font-size:14px;color:{PALETTE["text"]};margin-top:6px;line-height:20px;max-width:70ch;">'
        f'{html.escape(summary["recommendation"])}</div></div>',
        unsafe_allow_html=True,
    )

    event_html = build_event_timeline_html(df_hist, state.config.enable_events)
    if event_html:
        st.markdown(event_html, unsafe_allow_html=True)

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    m1, m2, m3, m4 = st.columns(4, gap="medium")
    with m1:
        st.metric("Total Pengeluaran", fmt_idr(summary["total_spent"]))
    with m2:
        st.metric("Sisa Uang Akhir", fmt_idr(summary["sisa_uang"]))
    with m3:
        st.metric(
            "Skor Kesehatan Akhir",
            f"{summary['gizi_akhir']:.0f} / 100",
            delta=f"Target {summary['target_gizi_min']:.0f}/100",
            delta_color="off",
        )
    with m4:
        st.metric(
            "Rata-rata per Porsi",
            f"{summary['avg_calories']:.0f} kkal",
            delta=f"Protein {summary['avg_proteins']:.1f} g | Karbo {summary['avg_carbohydrate']:.1f} g",
            delta_color="off",
        )

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    c_left, c_right = st.columns([1.0, 1.45], gap="medium")
    with c_left:
        _render_tier_donut(summary)
    with c_right:
        df_daily = daily_dataframe(state)
        _render_daily_spending_chart(df_daily)

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    _render_monthly_tier_calendar(df_daily, state.config.n_days)

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    st.markdown("#### Rata-rata Makronutrisi per Porsi Terkonsumsi")
    mc1, mc2, mc3 = st.columns(3, gap="medium")
    macro_cards = [
        (mc1, "Karbohidrat", summary["avg_carbohydrate"], MACROS["carbs"]),
        (mc2, "Protein", summary["avg_proteins"], MACROS["protein"]),
        (mc3, "Lemak", summary["avg_fat"], MACROS["fat"]),
    ]
    for col, label, val, color in macro_cards:
        with col:
            st.markdown(
                f"""
                <div class="fnb-card" style="padding:14px 18px;">
                    <div style="display:flex;align-items:center;gap:8px;font-size:13px;font-weight:600;color:{PALETTE['text_muted']};">
                        <span style="width:10px;height:10px;border-radius:9999px;background:{color};display:inline-block;"></span>
                        {label}
                    </div>
                    <div class="tabular-nums" style="font-size:22px;font-weight:700;color:{PALETTE['text']};margin-top:4px;">
                        {val:.1f} g
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("#### Log Lengkap Langkah Makan & Ekspor CSV")
    max_day = max(int(df_hist["day"].max()), 1)
    f1, f2, f3 = st.columns([1.4, 1.2, 1.2], gap="medium")
    with f1:
        search_menu = st.text_input(
            "Cari nama menu pada log",
            value="",
            placeholder="Contoh: tempe, ayam, mie",
            key="analytics_search_menu",
        )
    with f2:
        tier_filter = st.multiselect(
            "Filter Tier",
            options=["Mode Darurat", "Mode Warteg", "Mode Sehat / Sultan", "Puasa"],
            default=["Mode Darurat", "Mode Warteg", "Mode Sehat / Sultan", "Puasa"],
            key="analytics_tier_filter",
        )
    with f3:
        if max_day > 1:
            day_range = st.slider(
                "Rentang Hari",
                min_value=1,
                max_value=max_day,
                value=(1, max_day),
                key="analytics_day_range",
            )
        else:
            day_range = (1, 1)
            st.caption("Menampilkan Hari 1")

    filtered = df_hist[
        df_hist["tier_name"].isin(tier_filter)
        & (df_hist["day"] >= day_range[0])
        & (df_hist["day"] <= day_range[1])
    ]
    if search_menu.strip():
        filtered = filtered[
            filtered["name"].str.contains(search_menu.strip(), case=False, na=False, regex=False)
        ]

    export_df = pd.DataFrame(
        {
            "Hari": filtered["day"].astype(int),
            "Waktu": filtered["slot_label"],
            "Tier": filtered["tier_name"],
            "Menu Rekomendasi": filtered["name"],
            "Harga (Rp)": filtered["price"].round(0).astype(int),
            "Kalori (kkal)": filtered["calories"].round(1),
            "Protein (g)": filtered["proteins"].round(1),
            "Lemak (g)": filtered["fat"].round(1),
            "Karbo (g)": filtered["carbohydrate"].round(1),
            "dGizi": filtered["health_delta"].round(0).astype(int),
            "Sisa Saldo (Rp)": filtered["saldo"].round(0).astype(int),
            "Skor Gizi": filtered["gizi"].round(0).astype(int),
        }
    )

    st.caption(f"Menampilkan {len(export_df)} dari {len(df_hist)} langkah makan.")
    if export_df.empty:
        st.info("Tidak ada langkah makan yang cocok dengan filter saat ini.")
    st.dataframe(export_df, width="stretch", hide_index=True, height=360)

    csv_bytes = export_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Unduh Log Simulasi (CSV)",
        data=csv_bytes,
        file_name="log_survive_akhir_bulan.csv",
        mime="text/csv",
        disabled=export_df.empty,
        key="analytics_download_csv",
    )
