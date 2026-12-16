"""
Tab 3: Multi-experiment RL vs Baseline Benchmark view consuming models/*/results.json.
"""
from __future__ import annotations

import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    from src.backend import (
        load_all_experiments_benchmark,
        load_benchmark_results,
        load_demo_episode_text,
    )
    from src.ui.components import build_agent_legend_html
    from src.ui.styles import PALETTE, TIER_STYLES, fmt_idr
except ImportError:
    from backend import (
        load_all_experiments_benchmark,
        load_benchmark_results,
        load_demo_episode_text,
    )
    from ui.components import build_agent_legend_html
    from ui.styles import PALETTE, TIER_STYLES, fmt_idr


_POLICY_DISPLAY = {
    "rl": "MaskablePPO (RL)",
    "mc": "Monte-Carlo (RL)",
    "rule_pace_gizi": "Rule Pace-Gizi",
    "random": "Random Agent",
    "always_0": "Always Tier 0 (Darurat)",
    "always_1": "Always Tier 1 (Warteg)",
    "always_2": "Always Tier 2 (Sultan)",
}

_ALGO_GROUP_COLORS = {
    "MaskablePPO [64]": PALETTE["primary"],
    "Deep PPO [64, 64]": PALETTE["forest"],
    "Monte-Carlo Tabular": PALETTE["teal"],
}

_EVENT_FILTER_OPTIONS = (
    "Semua",
    "Events Off (Statis)",
    "Events On (Kiriman & Pengeluaran Acak)",
)

_POLICY_SHORT_LABELS = {
    "MaskablePPO (RL)": "MaskablePPO<br>(RL)",
    "Monte-Carlo (RL)": "Monte-Carlo<br>(RL)",
    "Rule Pace-Gizi": "Rule<br>Pace-Gizi",
    "Random Agent": "Random<br>Agent",
    "Always Tier 0 (Darurat)": "Always T0<br>(Darurat)",
    "Always Tier 1 (Warteg)": "Always T1<br>(Warteg)",
    "Always Tier 2 (Sultan)": "Always T2<br>(Sultan)",
}


def _format_exp_short_label(row: pd.Series) -> str:
    """Build a compact horizontal-axis label while keeping full exp_id in hover tooltips."""
    algo = str(row.get("algo", ""))
    net_arch = str(row.get("net_arch", ""))
    ent_coef = str(row.get("ent_coef", "-"))
    if algo == "mc":
        base = "MC"
    elif net_arch == "[64, 64]":
        base = "Deep PPO"
    elif ent_coef not in ("-", "0.01", ""):
        base = f"PPO ({ent_coef})"
    else:
        base = "PPO"

    parts = [base]
    if bool(row.get("penalty_streak")):
        parts.append("Streak")
    parts.append("On" if bool(row.get("enable_events")) else "Off")
    return " • ".join(parts)


def _format_policy_short_label(label: str) -> str:
    """Format strategy labels into compact two-line horizontal labels."""
    if label in _POLICY_SHORT_LABELS:
        return _POLICY_SHORT_LABELS[label]
    return label.replace(" (", "<br>(") if " (" in label else label


def _build_comparison_df(results: dict) -> tuple[pd.DataFrame, str]:
    args = results.get("args") or {}
    rl_label = "Monte-Carlo (RL)" if args.get("algo") == "mc" else "MaskablePPO (RL)"

    rows = []
    for key, metrics in (results.get("baseline") or {}).items():
        if not isinstance(metrics, dict):
            continue
        rows.append(
            {
                "key": key,
                "Strategi / Policy": _POLICY_DISPLAY.get(key, key),
                "Survival Rate (%)": float(metrics.get("survive", 0.0)) * 100.0,
                "Return Rata-rata": float(metrics.get("return", 0.0)),
                "Skor Gizi Akhir": float(metrics.get("gizi_akhir", 0.0)),
                "Sisa Uang Akhir (Rp)": float(metrics.get("sisa_uang", 0.0)),
                "Rata-rata Puasa": float(metrics.get("puasa", 0.0)),
                "Darurat (%)": float(metrics.get("pakai_t0", 0.0)) * 100.0,
                "Warteg (%)": float(metrics.get("pakai_t1", 0.0)) * 100.0,
                "Sehat / Sultan (%)": float(metrics.get("pakai_t2", 0.0)) * 100.0,
                "is_rl": False,
            }
        )

    rl_mean = results.get("rl_mean")
    if isinstance(rl_mean, dict) and rl_mean:
        rows.append(
            {
                "key": "rl",
                "Strategi / Policy": rl_label,
                "Survival Rate (%)": float(rl_mean.get("survive", 0.0)) * 100.0,
                "Return Rata-rata": float(rl_mean.get("return", 0.0)),
                "Skor Gizi Akhir": float(rl_mean.get("gizi_akhir", 0.0)),
                "Sisa Uang Akhir (Rp)": float(rl_mean.get("sisa_uang", 0.0)),
                "Rata-rata Puasa": float(rl_mean.get("puasa", 0.0)),
                "Darurat (%)": float(rl_mean.get("pakai_t0", 0.0)) * 100.0,
                "Warteg (%)": float(rl_mean.get("pakai_t1", 0.0)) * 100.0,
                "Sehat / Sultan (%)": float(rl_mean.get("pakai_t2", 0.0)) * 100.0,
                "is_rl": True,
            }
        )

    cols = [
        "key",
        "Strategi / Policy",
        "Survival Rate (%)",
        "Return Rata-rata",
        "Skor Gizi Akhir",
        "Sisa Uang Akhir (Rp)",
        "Rata-rata Puasa",
        "Darurat (%)",
        "Warteg (%)",
        "Sehat / Sultan (%)",
        "is_rl",
    ]
    if not rows:
        return pd.DataFrame(columns=cols), rl_label

    order = ["rl", "rule_pace_gizi", "random", "always_0", "always_1", "always_2"]
    df = pd.DataFrame(rows, columns=cols)
    df["sort_idx"] = df["key"].map(lambda k: order.index(k) if k in order else 99)
    df = df.sort_values("sort_idx").drop(columns=["sort_idx"]).reset_index(drop=True)
    return df, rl_label


def _render_empty_benchmark_state() -> None:
    st.markdown(
        f"""
        <div class="fnb-card" style="padding:24px;">
            <div style="font-size:18px;font-weight:700;color:{PALETTE['text']};">
                Data benchmark belum tersedia
            </div>
            <div style="font-size:14px;color:{PALETTE['text_muted']};margin-top:6px;line-height:20px;">
                Berkas <code>results.json</code> di folder <code>models/</code> belum ditemukan atau tidak dapat dibaca.
                Jalankan skrip pelatihan/evaluasi atau tarik pembaruan dari branch model tim:
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.code(
        "python train_baseline.py --algo ppo --timesteps 600000 --seeds 3 --out models/ppo-eventsOff",
        language="bash",
    )


def _render_cross_experiment_section(bundle: dict) -> list[dict]:
    summary_rows: list[dict] = bundle.get("summary_rows") or []
    if not summary_rows:
        return []

    st.markdown(
        f"""
        <div class="fnb-card" style="background:{PALETTE['primary_soft']};border-radius:20px;padding:18px 22px;">
            <div style="font-size:12px;font-weight:700;color:{PALETTE['primary_text']};text-transform:uppercase;letter-spacing:0.04em;">
                Eksperimen 1 sampai 3 &bull; {len(summary_rows)} Konfigurasi Model &bull; Seed Uji 10.000+
            </div>
            <div style="font-size:20px;font-weight:700;color:{PALETTE['text']};margin-top:4px;">
                Rekap Lintas Eksperimen: MaskablePPO [64] vs Deep PPO vs Monte-Carlo vs Rule Pace-Gizi
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    fc1, fc2 = st.columns([1.2, 1.3], gap="medium")
    with fc1:
        event_filter = st.radio(
            "Filter Skenario Event",
            options=_EVENT_FILTER_OPTIONS,
            index=0,
            horizontal=True,
            key="bench_event_filter",
        )
    with fc2:
        available_groups = [g for g in _ALGO_GROUP_COLORS if any(r["algo_group"] == g for r in summary_rows)]
        if not available_groups:
            available_groups = sorted({r["algo_group"] for r in summary_rows})
        algo_filter = st.multiselect(
            "Filter Algoritma & Arsitektur",
            options=available_groups,
            default=available_groups,
            key="bench_algo_filter",
        )

    filtered = [
        r
        for r in summary_rows
        if r["algo_group"] in algo_filter
        and (
            event_filter == "Semua"
            or (event_filter.startswith("Events Off") and not r["enable_events"])
            or (event_filter.startswith("Events On") and r["enable_events"])
        )
    ]

    if not filtered:
        st.info("Tidak ada eksperimen yang cocok dengan filter skenario dan algoritma saat ini.")
        return []

    best_ret_row = max(filtered, key=lambda r: r["return"])
    best_surv_row = max(filtered, key=lambda r: r["survive"])
    best_gizi_row = max(filtered, key=lambda r: r["gizi_akhir"])
    best_delta_row = max(filtered, key=lambda r: r["delta_vs_rule"])

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        st.metric(
            "Return RL Terbaik",
            f"{best_ret_row['return']:.2f}",
            delta=best_ret_row["exp_id"],
            delta_color="off",
        )
    with k2:
        st.metric(
            "Survival Rate Tertinggi",
            f"{best_surv_row['survive']:.2f}%",
            delta=best_surv_row["exp_id"],
            delta_color="off",
        )
    with k3:
        st.metric(
            "Skor Gizi Akhir Terbaik",
            f"{best_gizi_row['gizi_akhir']:.1f} / 100",
            delta=best_gizi_row["exp_id"],
            delta_color="off",
        )
    with k4:
        st.metric(
            "Selisih Terbaik vs Rule",
            f"{best_delta_row['delta_vs_rule']:+.2f}",
            delta=best_delta_row["exp_id"],
            delta_color="off",
        )

    df_x = pd.DataFrame(filtered).copy()
    df_x["short_label"] = df_x.apply(_format_exp_short_label, axis=1)
    y_order = list(df_x["short_label"])
    chart_height = max(340, 110 + len(df_x) * 28)

    col_l, col_r = st.columns(2, gap="medium")

    with col_l:
        fig_ret = go.Figure()
        for group_name, group_color in _ALGO_GROUP_COLORS.items():
            sub = df_x[df_x["algo_group"] == group_name]
            if sub.empty:
                continue
            fig_ret.add_trace(
                go.Bar(
                    name=group_name,
                    orientation="h",
                    y=sub["short_label"],
                    x=sub["return"],
                    error_x=dict(
                        type="data",
                        array=sub["return_std"],
                        visible=True,
                        color=PALETTE["text_muted"],
                        thickness=1.4,
                    ),
                    marker_color=group_color,
                    customdata=list(zip(sub["exp_id"], sub["return_std"])),
                    hovertemplate="<b>%{customdata[0]}</b><br>Return: %{x:.2f} ± %{customdata[1]:.2f}<extra></extra>",
                )
            )
        extra_groups = [g for g in df_x["algo_group"].unique() if g not in _ALGO_GROUP_COLORS]
        for group_name in extra_groups:
            sub = df_x[df_x["algo_group"] == group_name]
            fig_ret.add_trace(
                go.Bar(
                    name=group_name,
                    orientation="h",
                    y=sub["short_label"],
                    x=sub["return"],
                    error_x=dict(
                        type="data",
                        array=sub["return_std"],
                        visible=True,
                        color=PALETTE["text_muted"],
                        thickness=1.4,
                    ),
                    marker_color=PALETTE["primary"],
                    customdata=list(zip(sub["exp_id"], sub["return_std"])),
                    hovertemplate="<b>%{customdata[0]}</b><br>Return: %{x:.2f} ± %{customdata[1]:.2f}<extra></extra>",
                )
            )

        max_ret_x = float((df_x["return"] + df_x["return_std"]).max())
        if event_filter != "Semua":
            rule_ref = float(df_x["rule_return"].mean())
            max_ret_x = max(max_ret_x, rule_ref)
            fig_ret.add_vline(
                x=rule_ref,
                line_dash="dash",
                line_color=PALETTE["warning"],
                line_width=1.8,
                annotation_text=f"Rule ({rule_ref:.2f})",
                annotation_position="top right",
            )
        fig_ret.update_layout(
            title=dict(
                text="Return Rata-rata Lintas Eksperimen (± Std)",
                font=dict(size=15, color=PALETTE["text"]),
                y=0.98,
                yanchor="top",
            ),
            barcornerradius=5,
            bargap=0.25,
            height=chart_height,
            margin=dict(l=12, r=16, t=115, b=16),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            font=dict(family="Plus Jakarta Sans, Inter, sans-serif", color=PALETTE["text"]),
        )
        fig_ret.update_yaxes(
            categoryorder="array",
            categoryarray=y_order,
            autorange="reversed",
            showgrid=False,
            automargin=True,
        )
        fig_ret.update_xaxes(
            range=[0, max(1.0, max_ret_x * 1.12)],
            showgrid=True,
            gridcolor=PALETTE["border"],
            zeroline=False,
        )
        st.plotly_chart(fig_ret, width="stretch")

    with col_r:
        fig_sg = go.Figure()
        fig_sg.add_trace(
            go.Bar(
                name="Survival Rate (%)",
                orientation="h",
                y=df_x["short_label"],
                x=df_x["survive"],
                marker_color=PALETTE["primary"],
                customdata=df_x["exp_id"],
                hovertemplate="<b>%{customdata}</b><br>Survival: %{x:.2f}%<extra></extra>",
            )
        )
        fig_sg.add_trace(
            go.Bar(
                name="Skor Gizi Akhir",
                orientation="h",
                y=df_x["short_label"],
                x=df_x["gizi_akhir"],
                marker_color=PALETTE["teal"],
                opacity=0.88,
                customdata=df_x["exp_id"],
                hovertemplate="<b>%{customdata}</b><br>Skor Gizi: %{x:.1f}/100<extra></extra>",
            )
        )
        fig_sg.update_layout(
            title=dict(
                text="Survival Rate (%) & Skor Gizi Akhir",
                font=dict(size=15, color=PALETTE["text"]),
                y=0.98,
                yanchor="top",
            ),
            barmode="group",
            barcornerradius=4,
            bargap=0.22,
            bargroupgap=0.08,
            height=chart_height,
            margin=dict(l=12, r=16, t=115, b=16),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            font=dict(family="Plus Jakarta Sans, Inter, sans-serif", color=PALETTE["text"]),
        )
        fig_sg.update_yaxes(
            categoryorder="array",
            categoryarray=y_order,
            autorange="reversed",
            showgrid=False,
            automargin=True,
        )
        fig_sg.update_xaxes(range=[0, 108], showgrid=True, gridcolor=PALETTE["border"], zeroline=False)
        st.plotly_chart(fig_sg, width="stretch")

    rekap_df = pd.DataFrame(
        {
            "Eksperimen": df_x["exp_id"],
            "Algo": df_x["algo_group"],
            "Events": df_x["enable_events"].map(lambda v: "On" if v else "Off"),
            "Streak Penalty": df_x["penalty_streak"].map(lambda v: "Ya" if v else "Tidak"),
            "ent_coef": df_x["ent_coef"],
            "Survival (%)": df_x["survive"].round(2),
            "Return": df_x["return"].round(2),
            "Std Return": df_x["return_std"].round(2),
            "Skor Gizi": df_x["gizi_akhir"].round(1),
            "Sisa Uang (Rp)": df_x["sisa_uang"].round(0).astype(int),
            "Puasa": df_x["puasa"].round(2),
            "T0/T1/T2 (%)": [
                f"{r.pakai_t0:.0f}/{r.pakai_t1:.0f}/{r.pakai_t2:.0f}" for r in df_x.itertuples()
            ],
            "Rule Return": df_x["rule_return"].round(2),
            "Selisih vs Rule": df_x["delta_vs_rule"].round(2),
            "Best Seed": df_x["best_seed"].astype(int),
        }
    )

    st.dataframe(rekap_df, width="stretch", hide_index=True)
    st.download_button(
        label="Unduh Rekap Eksperimen (CSV)",
        data=rekap_df.to_csv(index=False).encode("utf-8"),
        file_name="rekap_eksperimen_rl.csv",
        mime="text/csv",
        key="bench_download_csv",
    )
    return filtered


def _render_experiment_detail(results: dict, exp_meta: dict | None = None) -> None:
    df_comp, rl_label = _build_comparison_df(results)
    if df_comp.empty:
        st.info("Berkas results.json belum memiliki metrik baseline maupun RL.")
        return

    rl_mean = results.get("rl_mean") or {}
    rl_std = results.get("rl_std") or {}
    args = results.get("args") or {}

    if exp_meta is not None:
        ent_txt = "-" if exp_meta["algo"] == "mc" else f"ent_coef {exp_meta['ent_coef']}"
        ev_txt = "Events On" if exp_meta["events"] else "Events Off"
        streak_txt = "Streak Penalty Aktif" if exp_meta["penalty_streak"] else "Tanpa Streak Penalty"
        steps_txt = (
            f"{int(args.get('episodes') or 30_000):,} episode"
            if exp_meta["algo"] == "mc"
            else f"{int(args.get('timesteps') or 600_000):,} timesteps"
        )
        pills = [
            f"Arsitektur: {exp_meta['net_arch']}",
            steps_txt,
            ent_txt,
            ev_txt,
            streak_txt,
            f"Best Seed: {exp_meta['best_seed']}",
        ]
        pills_html = "".join(
            f'<span class="fnb-pill" style="background:{PALETTE["surface_alt"]};color:{PALETTE["text"]};">'
            f"{html.escape(p)}</span>"
            for p in pills
        )
        st.markdown(
            f'<div style="display:flex;flex-wrap:wrap;gap:8px;margin:8px 0 10px 0;">{pills_html}</div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        f"""
        <div class="fnb-card" style="background:{PALETTE['surface']};border:1px solid {PALETTE['border']};box-shadow:none;border-radius:18px;padding:14px 18px;">
            <div style="font-size:12px;font-weight:700;color:{PALETTE['primary_text']};text-transform:uppercase;letter-spacing:0.04em;">
                Evaluasi Offline ({int(args.get('n_eval') or 300)} Episode &bull; {int(args.get('seeds') or 1)} Seed &bull; Seed Uji 10.000+)
            </div>
            <div style="font-size:18px;font-weight:700;color:{PALETTE['text']};margin-top:4px;">
                Detail {html.escape(rl_label)} vs Strategi Baseline
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4, gap="medium")
    with c1:
        st.metric(
            f"Survival {rl_label}",
            f"{rl_mean.get('survive', 0.0) * 100:.2f}%",
            delta=f"±{rl_std.get('survive', 0.0) * 100:.2f}%",
            delta_color="off",
        )
    with c2:
        st.metric(
            "Skor Gizi Akhir",
            f"{rl_mean.get('gizi_akhir', 0.0):.1f} / 100",
            delta=f"±{rl_std.get('gizi_akhir', 0.0):.2f}",
            delta_color="off",
        )
    with c3:
        st.metric(
            "Sisa Uang Akhir",
            fmt_idr(rl_mean.get("sisa_uang", 0.0)),
            delta=f"±{fmt_idr(rl_std.get('sisa_uang', 0.0))}",
            delta_color="off",
        )
    with c4:
        st.metric(
            "Rata-rata Puasa",
            f"{rl_mean.get('puasa', 0.0):.2f}x / bulan",
            delta=f"Return {rl_mean.get('return', 0.0):.2f}",
            delta_color="off",
        )

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    x_labels = [_format_policy_short_label(str(lbl)) for lbl in df_comp["Strategi / Policy"]]
    col_l, col_r = st.columns(2, gap="medium")

    with col_l:
        fig_surv = go.Figure()
        fig_surv.add_trace(
            go.Bar(
                name="Survival Rate (%)",
                x=x_labels,
                y=df_comp["Survival Rate (%)"],
                marker_color=[PALETTE["primary"] if r else PALETTE["teal"] for r in df_comp["is_rl"]],
                customdata=df_comp["Strategi / Policy"],
                hovertemplate="%{customdata}<br>Survival: %{y:.1f}%<extra></extra>",
            )
        )
        fig_surv.add_trace(
            go.Bar(
                name="Skor Gizi Akhir",
                x=x_labels,
                y=df_comp["Skor Gizi Akhir"],
                marker_color=PALETTE["warning"],
                opacity=0.85,
                customdata=df_comp["Strategi / Policy"],
                hovertemplate="%{customdata}<br>Skor Gizi: %{y:.1f}/100<extra></extra>",
            )
        )
        fig_surv.update_layout(
            title=dict(
                text="Survival Rate (%) & Skor Gizi Akhir",
                font=dict(size=15, color=PALETTE["text"]),
                y=0.96,
                yanchor="top",
            ),
            barmode="group",
            barcornerradius=6,
            bargap=0.24,
            bargroupgap=0.08,
            height=370,
            margin=dict(l=12, r=12, t=78, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            font=dict(family="Plus Jakarta Sans, Inter, sans-serif", color=PALETTE["text"]),
        )
        fig_surv.update_xaxes(showgrid=False, tickangle=0, automargin=True)
        fig_surv.update_yaxes(range=[0, 108], showgrid=True, gridcolor=PALETTE["border"], zeroline=False)
        st.plotly_chart(fig_surv, width="stretch")

    with col_r:
        fig_tier = go.Figure()
        tier_cols = [
            ("Darurat (%)", TIER_STYLES[0]["color"]),
            ("Warteg (%)", TIER_STYLES[1]["color"]),
            ("Sehat / Sultan (%)", TIER_STYLES[2]["color"]),
        ]
        for col_name, color in tier_cols:
            fig_tier.add_trace(
                go.Bar(
                    name=col_name.replace(" (%)", ""),
                    x=x_labels,
                    y=df_comp[col_name],
                    marker_color=color,
                    customdata=df_comp["Strategi / Policy"],
                    hovertemplate=f"%{{customdata}}<br>{col_name}: %{{y:.1f}}%<extra></extra>",
                )
            )
        fig_tier.update_layout(
            title=dict(
                text="Proporsi Pilihan Tier per Strategi (%)",
                font=dict(size=15, color=PALETTE["text"]),
                y=0.96,
                yanchor="top",
            ),
            barmode="stack",
            barcornerradius=5,
            bargap=0.28,
            height=370,
            margin=dict(l=12, r=12, t=78, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            font=dict(family="Plus Jakarta Sans, Inter, sans-serif", color=PALETTE["text"]),
        )
        fig_tier.update_xaxes(showgrid=False, tickangle=0, automargin=True)
        fig_tier.update_yaxes(range=[0, 105], showgrid=True, gridcolor=PALETTE["border"], zeroline=False)
        st.plotly_chart(fig_tier, width="stretch")

    st.markdown("#### Tabel Komparasi Lengkap")
    table_df = df_comp.drop(columns=["key", "is_rl"]).copy()
    for col in ["Survival Rate (%)", "Skor Gizi Akhir", "Darurat (%)", "Warteg (%)", "Sehat / Sultan (%)"]:
        table_df[col] = table_df[col].round(2)
    table_df["Return Rata-rata"] = table_df["Return Rata-rata"].round(2)
    table_df["Rata-rata Puasa"] = table_df["Rata-rata Puasa"].round(2)
    table_df["Sisa Uang Akhir (Rp)"] = table_df["Sisa Uang Akhir (Rp)"].round(0).astype(int)

    st.dataframe(table_df, width="stretch", hide_index=True)

    per_seed = results.get("rl_per_seed", [])
    best_seed_idx = exp_meta["best_seed"] if exp_meta is not None else (
        max(range(len(per_seed)), key=lambda i: float(per_seed[i].get("return", float("-inf"))))
        if per_seed
        else None
    )
    if per_seed:
        with st.expander("Rincian Evaluasi Per Seed", expanded=False):
            seed_rows = [
                {
                    "Seed": i,
                    "Status": "Terbaik" if i == best_seed_idx else "-",
                    "Survival Rate (%)": round(float(s.get("survive", 0.0)) * 100.0, 2),
                    "Return": round(float(s.get("return", 0.0)), 2),
                    "Skor Gizi Akhir": round(float(s.get("gizi_akhir", 0.0)), 2),
                    "Sisa Uang (Rp)": int(round(float(s.get("sisa_uang", 0.0)))),
                    "Rata-rata Puasa": round(float(s.get("puasa", 0.0)), 2),
                }
                for i, s in enumerate(per_seed)
            ]
            st.dataframe(pd.DataFrame(seed_rows), width="stretch", hide_index=True)

    if exp_meta is not None and exp_meta.get("has_demo"):
        demo_text = load_demo_episode_text(exp_meta["exp_id"])
        if demo_text:
            with st.expander(f"Contoh Rollout 1 Episode (`{exp_meta['exp_id']}/demo_episode.txt`)", expanded=False):
                lines = demo_text.strip().splitlines()
                if lines:
                    st.caption(f"Ringkasan akhir: `{lines[-1]}`")
                st.code(demo_text, language="text")


def render_benchmark_view() -> None:
    """Render Tab 3: Multi-Experiment RL vs Baseline Benchmark."""
    single_results = load_benchmark_results()
    if not single_results or (not single_results.get("baseline") and not single_results.get("rl_mean")):
        _render_empty_benchmark_state()
        return

    bundle = load_all_experiments_benchmark()
    summary_rows = bundle.get("summary_rows") or []

    if summary_rows:
        filtered_rows = _render_cross_experiment_section(bundle)
        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
        st.markdown("#### Inspeksi Detail Eksperimen vs 5 Baseline")
        candidates = filtered_rows or summary_rows
        cand_ids = [r["exp_id"] for r in candidates]
        by_id = bundle["by_id"]

        default_exp = (
            "ppo-pinaltyStreak-eventsOff"
            if "ppo-pinaltyStreak-eventsOff" in cand_ids
            else (
                "ppo-entCoef0.002-pinaltyStreak-eventsOn"
                if "ppo-entCoef0.002-pinaltyStreak-eventsOn" in cand_ids
                else cand_ids[0]
            )
        )
        if st.session_state.get("bench_detail_exp") not in cand_ids:
            st.session_state["bench_detail_exp"] = default_exp

        selected_id = st.selectbox(
            "Pilih Eksperimen Detail",
            options=cand_ids,
            format_func=lambda eid: f"{eid} — {by_id[eid]['label']}",
            key="bench_detail_exp",
        )
        selected_meta = by_id[selected_id]
        _render_experiment_detail(selected_meta["results"], exp_meta=selected_meta)
    else:
        _render_experiment_detail(single_results, exp_meta=None)

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    with st.expander("Panduan 3 Tier Menu & Cara Agen RL Menyeimbangkan Budget", expanded=False):
        st.markdown(build_agent_legend_html(), unsafe_allow_html=True)
