"""
Tab 3: RL vs Baseline Benchmark view consuming models/results.json.
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    from src.backend import load_benchmark_results
    from src.ui.components import build_agent_legend_html
    from src.ui.styles import PALETTE, TIER_STYLES, fmt_idr
except ImportError:
    from backend import load_benchmark_results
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


def render_benchmark_view() -> None:
    """Render Tab 3: RL vs Baseline Benchmark from models/results.json."""
    results = load_benchmark_results()
    if not results:
        st.markdown(
            f"""
            <div class="fnb-card" style="padding:24px;">
                <div style="font-size:18px;font-weight:700;color:{PALETTE['text']};">
                    Data benchmark belum tersedia
                </div>
                <div style="font-size:14px;color:{PALETTE['text_muted']};margin-top:6px;line-height:20px;">
                    Berkas <code>models/results.json</code> belum ditemukan atau tidak dapat dibaca.
                    Jalankan skrip pelatihan/evaluasi atau tarik pembaruan dari branch model tim:
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.code("python src/train.py --algo ppo --timesteps 600000 --seeds 3 --out models", language="bash")
        return

    df_comp, rl_label = _build_comparison_df(results)
    if df_comp.empty:
        st.info("Berkas models/results.json belum memiliki metrik baseline maupun RL.")
        return

    rl_mean = results.get("rl_mean") or {}
    rl_std = results.get("rl_std") or {}
    args = results.get("args") or {}

    st.markdown(
        f"""
        <div class="fnb-card" style="background:{PALETTE['primary_soft']};border-radius:20px;padding:18px 22px;">
            <div style="font-size:12px;font-weight:700;color:{PALETTE['primary_text']};text-transform:uppercase;letter-spacing:0.04em;">
                Evaluasi Offline ({int(args.get('n_eval') or 300)} Episode &bull; {int(args.get('seeds') or 1)} Seed &bull; Seed Uji 10.000+)
            </div>
            <div style="font-size:20px;font-weight:700;color:{PALETTE['text']};margin-top:4px;">
                Performa {rl_label} vs Strategi Baseline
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
    col_l, col_r = st.columns(2, gap="medium")

    with col_l:
        fig_surv = go.Figure()
        fig_surv.add_trace(
            go.Bar(
                name="Survival Rate (%)",
                x=df_comp["Strategi / Policy"],
                y=df_comp["Survival Rate (%)"],
                marker_color=[PALETTE["primary"] if r else PALETTE["teal"] for r in df_comp["is_rl"]],
                hovertemplate="%{x}<br>Survival: %{y:.1f}%<extra></extra>",
            )
        )
        fig_surv.add_trace(
            go.Bar(
                name="Skor Gizi Akhir",
                x=df_comp["Strategi / Policy"],
                y=df_comp["Skor Gizi Akhir"],
                marker_color=PALETTE["warning"],
                opacity=0.85,
                hovertemplate="%{x}<br>Skor Gizi: %{y:.1f}/100<extra></extra>",
            )
        )
        fig_surv.update_layout(
            title=dict(text="Survival Rate (%) & Skor Gizi Akhir", font=dict(size=15, color=PALETTE["text"])),
            barmode="group",
            barcornerradius=6,
            height=330,
            margin=dict(l=10, r=10, t=42, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
            font=dict(family="Plus Jakarta Sans, Inter, sans-serif", color=PALETTE["text"]),
        )
        fig_surv.update_xaxes(showgrid=False)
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
                    x=df_comp["Strategi / Policy"],
                    y=df_comp[col_name],
                    marker_color=color,
                    hovertemplate=f"%{{x}}<br>{col_name}: %{{y:.1f}}%<extra></extra>",
                )
            )
        fig_tier.update_layout(
            title=dict(text="Proporsi Pilihan Tier per Strategi (%)", font=dict(size=15, color=PALETTE["text"])),
            barmode="stack",
            barcornerradius=5,
            height=330,
            margin=dict(l=10, r=10, t=42, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
            font=dict(family="Plus Jakarta Sans, Inter, sans-serif", color=PALETTE["text"]),
        )
        fig_tier.update_xaxes(showgrid=False)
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
    if per_seed:
        with st.expander("Rincian Evaluasi Per Seed", expanded=False):
            seed_rows = [
                {
                    "Seed": i,
                    "Survival Rate (%)": round(float(s.get("survive", 0.0)) * 100.0, 2),
                    "Return": round(float(s.get("return", 0.0)), 2),
                    "Skor Gizi Akhir": round(float(s.get("gizi_akhir", 0.0)), 2),
                    "Sisa Uang (Rp)": int(round(float(s.get("sisa_uang", 0.0)))),
                    "Rata-rata Puasa": round(float(s.get("puasa", 0.0)), 2),
                }
                for i, s in enumerate(per_seed)
            ]
            st.dataframe(pd.DataFrame(seed_rows), width="stretch", hide_index=True)

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    with st.expander("Panduan 3 Tier Menu & Cara Agen RL Menyeimbangkan Budget", expanded=False):
        st.markdown(build_agent_legend_html(), unsafe_allow_html=True)
