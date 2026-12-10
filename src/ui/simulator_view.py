"""
Interactive Live Simulator view (Tab 1) implementing MVP and supporting components
in the fused Fresh Nutri-Bento (Yazio-inspired) style.
"""
from __future__ import annotations

import html
from typing import Optional

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

try:
    from src.backend import (
        POLICY_LABELS,
        SimulationState,
        build_end_summary,
        create_simulation,
        get_today_slots,
        history_dataframe,
        run_full_month,
        step_day,
        step_once,
    )
    from src.ui.sidebar import STATE_KEY
    from src.ui.styles import MACROS, PALETTE, TIER_STYLES
except ImportError:
    from backend import (
        POLICY_LABELS,
        SimulationState,
        build_end_summary,
        create_simulation,
        get_today_slots,
        history_dataframe,
        run_full_month,
        step_day,
        step_once,
    )
    from ui.sidebar import STATE_KEY
    from ui.styles import MACROS, PALETTE, TIER_STYLES


def _fmt_idr(value: float) -> str:
    return f"Rp{value:,.0f}".replace(",", ".")


def _tier_badge_style(tier_used: Optional[int], skipped: bool, pending: bool = False) -> dict:
    if pending:
        return {"label": "Menunggu", "color": PALETTE["text_muted"], "text": PALETTE["text_muted"], "bg": PALETTE["surface_alt"]}
    if skipped:
        return TIER_STYLES["skip"]
    if tier_used in TIER_STYLES:
        return TIER_STYLES[int(tier_used)]
    return {"label": "Lainnya", "color": PALETTE["text_muted"], "text": PALETTE["text_muted"], "bg": PALETTE["surface_alt"]}


def _gizi_status_meta(gizi: float, target: float, gizi_aman: float) -> tuple[str, str, str]:
    """Return (label, ring_color, soft_bg) following non-punitive color rules."""
    if gizi <= 0.0:
        return "Perlu Perhatian (Sakit)", PALETTE["error"], PALETTE["error_soft"]
    if gizi < gizi_aman:
        return "Waspada Gizi", PALETTE["warning"], PALETTE["warning_soft"]
    if gizi < target:
        return "Cukup (Di Bawah Target)", PALETTE["warning"], PALETTE["warning_soft"]
    return "Aman & Sesuai Target", PALETTE["primary"], PALETTE["primary_soft"]


def _nutrition_ring_figure(gizi: float, target: float, gizi_aman: float) -> go.Figure:
    """Create a Yazio-inspired circular progress ring for Skor Gizi."""
    clamped = max(0.0, min(100.0, float(gizi)))
    _, ring_color, _ = _gizi_status_meta(clamped, target, gizi_aman)

    fig = go.Figure(
        data=[
            go.Pie(
                values=[clamped, max(100.0 - clamped, 0.001)],
                hole=0.76,
                sort=False,
                direction="clockwise",
                rotation=0,
                textinfo="none",
                hoverinfo="skip",
                marker=dict(
                    colors=[ring_color, PALETTE["surface_alt"]],
                    line=dict(color=PALETTE["surface"], width=0),
                ),
            )
        ]
    )
    fig.update_layout(
        showlegend=False,
        margin=dict(l=4, r=4, t=4, b=4),
        height=168,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        annotations=[
            dict(
                text=(
                    f"<span style='font-size:28px;font-weight:800;color:{PALETTE['text']};'>"
                    f"{clamped:.0f}</span><br>"
                    f"<span style='font-size:12px;color:{PALETTE['text_muted']};'>/ 100 gizi</span>"
                ),
                x=0.5,
                y=0.5,
                showarrow=False,
            )
        ],
    )
    return fig


def _macro_bars_html(slots: list[dict]) -> str:
    """Build thin Yazio-inspired macro bars from the active day's logged meals."""
    carbs = sum(float(s.get("carbohydrate") or 0.0) for s in slots if not s.get("pending"))
    protein = sum(float(s.get("proteins") or 0.0) for s in slots if not s.get("pending"))
    fat = sum(float(s.get("fat") or 0.0) for s in slots if not s.get("pending"))
    total_g = max(carbs + protein + fat, 1.0)

    bars = [
        ("Karbohidrat", carbs, MACROS["carbs"]),
        ("Protein", protein, MACROS["protein"]),
        ("Lemak", fat, MACROS["fat"]),
    ]
    rows_html = []
    for label, val, color in bars:
        pct = min(100.0, (val / total_g) * 100.0) if (carbs + protein + fat) > 0 else 0.0
        rows_html.append(
            f"<div style='margin-top:8px;'>"
            f"  <div style='display:flex;justify-content:space-between;font-size:12px;font-weight:600;color:{PALETTE['text']};'>"
            f"    <span>{label}</span>"
            f"    <span class='tabular-nums' style='color:{PALETTE['text_muted']};'>{val:.1f} g</span>"
            f"  </div>"
            f"  <div style='height:6px;width:100%;background:{PALETTE['surface_alt']};border-radius:9999px;margin-top:4px;overflow:hidden;'>"
            f"    <div style='height:100%;width:{pct:.1f}%;background:{color};border-radius:9999px;'></div>"
            f"  </div>"
            f"</div>"
        )
    return "".join(rows_html)


def _render_hero_section(state: SimulationState) -> None:
    cfg = state.config
    env = state.env
    slots = get_today_slots(state)
    day_display = slots[0]["day"] if slots else 1
    pace = float(state.obs[4])
    policy_label = POLICY_LABELS.get(cfg.policy_type, cfg.policy_type)

    if not state.history:
        pace_note = "Siap memulai simulasi 30 hari. Klik Simulasikan 1 Bulan atau jalankan bertahap."
    elif pace >= 1.0:
        pace_note = f"Anggaran harian cukup leluasa (pace {pace:.2f}x rata-rata Warteg)."
    elif pace >= 0.7:
        pace_note = f"Anggaran terkendali (pace {pace:.2f}x rata-rata Warteg), ideal memadukan Warteg dan Darurat."
    else:
        pace_note = f"Anggaran mengetat (pace {pace:.2f}x rata-rata Warteg), sistem mengutamakan pilihan hemat."

    col_hero, col_ring = st.columns([2.15, 1.0], gap="medium")

    with col_hero:
        st.markdown(
            f"""
            <div class="fnb-hero">
                <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
                    <span class="fnb-pill" style="background:rgba(255,255,255,0.16);color:#FFFFFF;">
                        {html.escape(policy_label)}
                    </span>
                    <span class="fnb-pill" style="background:rgba(255,255,255,0.16);color:#FFFFFF;">
                        Pola {cfg.meals_per_day}x/hari ({env.total_steps} langkah)
                    </span>
                </div>
                <div style="margin-top:16px;font-size:14px;color:rgba(255,255,255,0.82);font-weight:500;">
                    Hari ke-{day_display} dari {cfg.n_days} &bull; Sisa Saldo
                </div>
                <div class="tabular-nums" style="font-size:38px;font-weight:800;line-height:46px;letter-spacing:-0.01em;margin-top:4px;">
                    {_fmt_idr(env.saldo)}
                </div>
                <div style="margin-top:10px;font-size:14px;color:rgba(255,255,255,0.9);line-height:20px;max-width:65ch;">
                    {html.escape(pace_note)}
                </div>
                <div style="margin-top:16px;display:flex;gap:12px;flex-wrap:wrap;font-size:12px;color:rgba(255,255,255,0.85);">
                    <span class="tabular-nums">Modal awal: {_fmt_idr(env.budget_awal)}</span>
                    <span>&bull;</span>
                    <span class="tabular-nums">Target kesehatan: {cfg.target_gizi_min:.0f}/100</span>
                    <span>&bull;</span>
                    <span class="tabular-nums">Progres: {env.t}/{env.total_steps} makan</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_ring:
        status_text, _, status_bg = _gizi_status_meta(env.gizi, cfg.target_gizi_min, cfg.gizi_aman)
        badge_text_color = PALETTE["primary_text"] if status_bg == PALETTE["primary_soft"] else PALETTE["text"]
        st.markdown("<div class='fnb-card' style='padding:16px 18px;'>", unsafe_allow_html=True)
        st.markdown(
            f"<div style='display:flex;justify-content:space-between;align-items:center;'>"
            f"  <span style='font-size:14px;font-weight:700;color:{PALETTE['text']};'>Skor Gizi</span>"
            f"  <span class='fnb-pill' style='background:{status_bg};color:{badge_text_color};'>{html.escape(status_text)}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )
        st.plotly_chart(
            _nutrition_ring_figure(env.gizi, cfg.target_gizi_min, cfg.gizi_aman),
            width="stretch",
            config={"displayModeBar": False},
        )
        st.markdown(
            f"<div style='font-size:12px;font-weight:600;color:{PALETTE['text_muted']};margin-top:-6px;'>"
            f"Asupan makro hari ke-{day_display}"
            f"</div>"
            + _macro_bars_html(slots),
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)


def _render_notices(state: SimulationState) -> None:
    notices: list[tuple[str, str, str]] = []
    if state.fallback_notice:
        notices.append(("Info", state.fallback_notice, "info"))
    if state.model_compatibility_note:
        notices.append(("Catatan Pola 2x", state.model_compatibility_note, "info"))

    if state.history:
        last = state.history[-1]
        if last.get("skipped"):
            notices.append(
                (
                    "Saldo Tidak Cukup",
                    f"Pada Hari {last['day']} ({last['slot_label']}), saldo belum mencukupi menu termurah sehingga waktu makan ini dilewati (dGizi {last['health_delta']:+.0f}).",
                    "error",
                )
            )
        elif last.get("downgraded"):
            notices.append(
                (
                    "Penyesuaian Tier Otomatis",
                    f"Agen meminta Tier {last['tier_requested']}, namun saldo menyesuaikan ke {last['tier_name']} ({_fmt_idr(last['price'])}).",
                    "info",
                )
            )

        if last.get("streak_darurat", 0) >= 3 and not state.done:
            notices.append(
                (
                    "Jaga Keseimbangan Gizi",
                    f"Tercatat {last['streak_darurat']}x berturut-turut memilih Mode Darurat. Jika saldo memungkinkan, sisipkan Mode Warteg agar skor kesehatan tetap terjaga.",
                    "warning",
                )
            )

        if last.get("event_kiriman", 0.0) > 0:
            notices.append(
                (
                    "Event Kiriman Uang",
                    f"Saldo bertambah {_fmt_idr(last['event_kiriman'])} dari kiriman tengah bulan.",
                    "success",
                )
            )
        if last.get("event_pengeluaran", 0.0) > 0:
            notices.append(
                (
                    "Event Pengeluaran Mendadak",
                    f"Ada pengeluaran tak terduga sebesar {_fmt_idr(last['event_pengeluaran'])}.",
                    "warning",
                )
            )

    tone_map = {
        "info": (PALETTE["info_soft"], "#1D4ED8"),
        "warning": (PALETTE["warning_soft"], "#92400E"),
        "error": (PALETTE["error_soft"], "#B91C1C"),
        "success": (PALETTE["primary_soft"], PALETTE["primary_text"]),
    }
    for title, msg, tone in notices:
        bg, fg = tone_map[tone]
        st.markdown(
            f"<div style='background:{bg};color:{fg};border-radius:12px;padding:10px 14px;"
            f"margin-top:10px;font-size:13px;line-height:19px;'>"
            f"<strong>{html.escape(title)}:</strong> {html.escape(msg)}"
            f"</div>",
            unsafe_allow_html=True,
        )


def _render_controls(state: SimulationState) -> None:
    cfg = state.config
    st.markdown("#### Kontrol Simulasi")

    if cfg.policy_type != "manual":
        c1, c2, c3, c4 = st.columns([2.0, 1.0, 1.0, 1.0], gap="small")
        with c1:
            if st.button(
                "Simulasikan 1 Bulan",
                type="primary",
                disabled=state.done,
                width="stretch",
                key="btn_run_month",
            ):
                run_full_month(state)
                st.rerun()
        with c2:
            if st.button(
                "+1 Makan",
                disabled=state.done,
                width="stretch",
                key="btn_step_meal",
            ):
                step_once(state)
                st.rerun()
        with c3:
            if st.button(
                "+1 Hari",
                disabled=state.done,
                width="stretch",
                key="btn_step_day",
            ):
                step_day(state)
                st.rerun()
        with c4:
            if st.button(
                "Reset",
                width="stretch",
                key="btn_reset_main",
            ):
                st.session_state[STATE_KEY] = create_simulation(cfg)
                st.rerun()
        return

    # Manual Play Mode (uses affordable_tiers / action_masks)
    afford = state.env.affordable_tiers()
    cat = state.env.catalog
    cols = st.columns([1.2, 1.2, 1.2, 0.9], gap="small")
    tier_meta = [
        (0, "Mode Darurat", f"{_fmt_idr(cat.min_price[0])} - {_fmt_idr(cat.max_price[0])}"),
        (1, "Mode Warteg", f"{_fmt_idr(cat.min_price[1])} - {_fmt_idr(cat.max_price[1])}"),
        (2, "Mode Sehat / Sultan", f"{_fmt_idr(cat.min_price[2])} - {_fmt_idr(cat.max_price[2])}"),
    ]

    for idx, label, price_range in tier_meta:
        with cols[idx]:
            can_buy = bool(afford[idx]) and not state.done
            btn_type = "primary" if (idx == 1 and can_buy) else "secondary"
            if st.button(
                f"{label} ({price_range})",
                type=btn_type,
                disabled=not can_buy,
                width="stretch",
                key=f"btn_manual_t{idx}",
            ):
                step_once(state, manual_action=idx)
                st.rerun()
            if not state.done and not afford[idx]:
                st.caption(f"Saldo kurang (min {_fmt_idr(cat.min_price[idx])})")

    with cols[3]:
        if st.button("Reset", width="stretch", key="btn_manual_reset"):
            st.session_state[STATE_KEY] = create_simulation(cfg)
            st.rerun()

    if not state.done and not afford.any():
        if st.button(
            "Lanjutkan (Saldo Habis: Puasa)",
            type="primary",
            width="stretch",
            key="btn_manual_skip",
        ):
            step_once(state, manual_action=0)
            st.rerun()


def _render_kpi_strip(state: SimulationState) -> None:
    env = state.env
    cfg = state.config
    last = state.history[-1] if state.history else None

    if last is None:
        day_val = f"Hari 1 / {cfg.n_days}"
        day_delta = f"0 / {env.total_steps} langkah"
        saldo_delta = "Belum ada pengeluaran"
        gizi_delta = f"Target {cfg.target_gizi_min:.0f}/100"
        streak_val = 0
    else:
        day_val = f"Hari {last['day']} / {cfg.n_days}"
        day_delta = f"{last['slot_label']} • Langkah {last['step']}/{env.total_steps}"
        saldo_delta = f"-{_fmt_idr(last['price'])}" if last["price"] > 0 else "Rp0 (Puasa)"
        gizi_delta = f"dGizi {last['health_delta']:+.0f} • Target {cfg.target_gizi_min:.0f}"
        streak_val = int(last["streak_darurat"])

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        st.metric("Hari / Waktu Makan", day_val, delta=day_delta, delta_color="off")
    with k2:
        st.metric("Sisa Saldo", _fmt_idr(env.saldo), delta=saldo_delta, delta_color="off")
    with k3:
        st.metric("Skor Gizi", f"{env.gizi:.0f} / 100", delta=gizi_delta, delta_color="off")
    with k4:
        st.metric(
            "Puasa & Streak Darurat",
            f"{env.n_skip}x puasa",
            delta=f"Streak Darurat: {streak_val}",
            delta_color="off",
        )


def _render_today_slots(state: SimulationState) -> None:
    slots = get_today_slots(state)
    day_num = slots[0]["day"]
    st.markdown(f"#### Menu Hari ke-{day_num}")

    cols = st.columns(len(slots), gap="medium")
    for col, s in zip(cols, slots):
        pending = bool(s.get("pending", False))
        skipped = bool(s.get("skipped", False))
        style = _tier_badge_style(s.get("tier_used"), skipped=skipped, pending=pending)

        with col:
            if pending:
                st.markdown(
                    f"""
                    <div class="fnb-card" style="min-height:165px;border:1px dashed {PALETTE['border']};box-shadow:none;">
                        <div style="display:flex;justify-content:space-between;align-items:center;">
                            <span style="font-size:15px;font-weight:700;color:{PALETTE['text']};">{html.escape(s['slot_label'])}</span>
                            <span class="fnb-pill" style="background:{style['bg']};color:{style['text']};">{html.escape(style['label'])}</span>
                        </div>
                        <div style="margin-top:26px;font-size:14px;color:{PALETTE['text_muted']};">
                            Belum ada pilihan menu untuk slot ini.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                dg = float(s.get("health_delta", 0.0))
                dg_color = PALETTE["primary_text"] if dg > 0 else (PALETTE["error"] if skipped else "#92400E")
                st.markdown(
                    f"""
                    <div class="fnb-card" style="min-height:165px;">
                        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
                            <span style="font-size:15px;font-weight:700;color:{PALETTE['text']};">{html.escape(s['slot_label'])}</span>
                            <span class="fnb-pill" style="background:{style['bg']};color:{style['text']};">{html.escape(style['label'])}</span>
                        </div>
                        <div style="margin-top:12px;font-size:16px;font-weight:600;line-height:22px;color:{PALETTE['text']};min-height:44px;">
                            {html.escape(str(s['name']))}
                        </div>
                        <div class="tabular-nums" style="margin-top:8px;display:flex;justify-content:space-between;font-size:13px;font-weight:600;">
                            <span style="color:{PALETTE['text']};">{_fmt_idr(float(s['price']))}</span>
                            <span style="color:{dg_color};">dGizi {dg:+.0f}</span>
                        </div>
                        <div style="margin-top:10px;display:flex;gap:6px;flex-wrap:wrap;">
                            <span class="fnb-macro-chip">{float(s['calories']):.0f} kkal</span>
                            <span class="fnb-macro-chip"><span style="color:{MACROS['carbs']};">&bull;</span> K {float(s['carbohydrate']):.1f} g</span>
                            <span class="fnb-macro-chip"><span style="color:{MACROS['protein']};">&bull;</span> P {float(s['proteins']):.1f} g</span>
                            <span class="fnb-macro-chip"><span style="color:{MACROS['fat']};">&bull;</span> L {float(s['fat']):.1f} g</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


def _render_trajectory_chart(state: SimulationState, df_hist: pd.DataFrame) -> None:
    st.markdown("#### Tren Saldo Uang vs Skor Kesehatan (Hari ke-1 sampai ke-30)")
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    hover_text = [
        (
            f"Hari {int(r.day)} ({r.slot_label})<br>"
            f"Menu: {r.name}<br>"
            f"Saldo: {_fmt_idr(r.saldo)}<br>"
            f"Skor Gizi: {r.gizi:.0f}/100"
        )
        for r in df_hist.itertuples()
    ]

    fig.add_trace(
        go.Scatter(
            x=df_hist["step"],
            y=df_hist["saldo"],
            name="Sisa Saldo (Rp)",
            mode="lines",
            line=dict(color=PALETTE["teal"], width=2.8, shape="spline", smoothing=0.35),
            hovertext=hover_text,
            hoverinfo="text",
        ),
        secondary_y=False,
    )

    fig.add_trace(
        go.Scatter(
            x=df_hist["step"],
            y=df_hist["gizi"],
            name="Skor Gizi (0-100)",
            mode="lines",
            line=dict(color=PALETTE["primary"], width=2.8, shape="spline", smoothing=0.35),
            hovertext=hover_text,
            hoverinfo="text",
        ),
        secondary_y=True,
    )

    fig.add_hline(
        y=state.config.target_gizi_min,
        line_dash="dash",
        line_color=PALETTE["primary_text"],
        line_width=1.5,
        annotation_text=f"Target ({state.config.target_gizi_min:.0f})",
        annotation_position="top left",
        secondary_y=True,
    )
    fig.add_hline(
        y=state.config.gizi_aman,
        line_dash="dot",
        line_color=PALETTE["text_muted"],
        line_width=1.2,
        annotation_text=f"Batas Aman ({state.config.gizi_aman:.0f})",
        annotation_position="bottom left",
        secondary_y=True,
    )

    fig.update_layout(
        height=340,
        margin=dict(l=12, r=12, t=28, b=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        font=dict(family="Plus Jakarta Sans, Inter, sans-serif", color=PALETTE["text"]),
        hovermode="x unified",
    )
    fig.update_xaxes(
        title_text="Langkah Makan",
        showgrid=False,
        zeroline=False,
    )
    fig.update_yaxes(
        title_text="Sisa Saldo (Rp)",
        secondary_y=False,
        showgrid=True,
        gridcolor=PALETTE["border"],
        zeroline=False,
        tickprefix="Rp",
        tickformat=",.0f",
    )
    fig.update_yaxes(
        title_text="Skor Gizi (0-100)",
        secondary_y=True,
        range=[0, 105],
        showgrid=False,
        zeroline=False,
    )

    st.plotly_chart(fig, width="stretch")


def _render_end_summary(state: SimulationState) -> None:
    summary = build_end_summary(state)
    tone = summary["status_tone"]
    tone_colors = {
        "success": (PALETTE["primary_soft"], PALETTE["primary_text"]),
        "warning": (PALETTE["warning_soft"], "#92400E"),
        "error": (PALETTE["error_soft"], "#B91C1C"),
        "info": (PALETTE["info_soft"], "#1D4ED8"),
    }
    bg, fg = tone_colors.get(tone, (PALETTE["surface"], PALETTE["text"]))

    st.markdown(
        f"""
        <div class="fnb-card" style="background:{bg};border-radius:24px;margin-top:8px;">
            <div style="font-size:12px;font-weight:700;letter-spacing:0.04em;color:{fg};text-transform:uppercase;">
                Ringkasan Akhir Bulan
            </div>
            <div style="font-size:22px;font-weight:700;color:{PALETTE['text']};margin-top:4px;">
                {html.escape(summary['status_label'])}
            </div>
            <div style="font-size:14px;color:{PALETTE['text']};margin-top:6px;line-height:20px;max-width:70ch;">
                {html.escape(summary['recommendation'])}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4, gap="medium")
    tc = summary["tier_counts"]
    td = summary["tier_days"]
    with c1:
        st.metric("Total Pengeluaran", _fmt_idr(summary["total_spent"]))
    with c2:
        st.metric("Sisa Uang Akhir", _fmt_idr(summary["sisa_uang"]))
    with c3:
        st.metric(
            "Skor Kesehatan Akhir",
            f"{summary['gizi_akhir']:.0f} / 100",
            delta=f"Target {summary['target_gizi_min']:.0f}/100",
            delta_color="off",
        )
    with c4:
        st.metric(
            "Komposisi Porsi",
            f"D:{tc['darurat']} | W:{tc['warteg']} | S:{tc['sultan']}",
            delta=f"Hari: D {td['darurat']} / W {td['warteg']} / S {td['sultan']} / Puasa {summary['n_skip']}x",
            delta_color="off",
        )


def _render_meal_log_table(df_hist: pd.DataFrame) -> None:
    st.markdown("#### Tabel Log Harian & Rekomendasi Menu")
    tier_choices = ["Semua", "Mode Darurat", "Mode Warteg", "Mode Sehat / Sultan", "Puasa"]
    selected_tier = st.selectbox(
        "Filter Tier pada Log",
        options=tier_choices,
        index=0,
        key="sim_log_tier_filter",
    )

    filtered = df_hist if selected_tier == "Semua" else df_hist[df_hist["tier_name"] == selected_tier]
    display_df = pd.DataFrame(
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

    st.dataframe(
        display_df,
        width="stretch",
        hide_index=True,
        height=320,
    )


def render_simulator_view(state: SimulationState) -> None:
    """Render Tab 1: Live Simulator."""
    _render_hero_section(state)
    _render_notices(state)

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    _render_controls(state)

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    _render_kpi_strip(state)

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    _render_today_slots(state)

    df_hist = history_dataframe(state)
    if df_hist.empty:
        st.markdown(
            f"""
            <div class="fnb-card" style="margin-top:16px;text-align:center;padding:28px 20px;">
                <div style="font-size:18px;font-weight:600;color:{PALETTE['text']};">
                    Belum ada simulasi berjalan
                </div>
                <div style="font-size:14px;color:{PALETTE['text_muted']};margin-top:6px;">
                    Atur uang saku bulanan, target kesehatan, dan pola makan di sidebar, lalu klik
                    <strong>Simulasikan 1 Bulan</strong> atau pilih menu secara bertahap.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    if state.done:
        st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
        _render_end_summary(state)

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    _render_trajectory_chart(state, df_hist)

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    _render_meal_log_table(df_hist)
