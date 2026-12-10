"""
Tab 4: Interactive Menu Catalog Explorer consuming data/menu_catalog_clean.csv.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

try:
    from src.backend import load_catalog_df
    from src.ui.styles import PALETTE, TIER_STYLES, fmt_idr
except ImportError:
    from backend import load_catalog_df
    from ui.styles import PALETTE, TIER_STYLES, fmt_idr


def render_catalog_view() -> None:
    """Render Tab 4: Searchable and filterable student meal catalog explorer."""
    df = load_catalog_df(exclude_raw=False)
    if df.empty:
        st.info("Katalog menu kosong.")
        return

    st.markdown("#### Ringkasan Katalog per Tier")
    cols = st.columns(3, gap="medium")
    for tid, col in zip((0, 1, 2), cols):
        sub = df[df["tier_id"] == tid]
        style = TIER_STYLES[tid]
        with col:
            st.markdown(
                f"""
                <div class="fnb-card" style="padding:16px 18px;">
                    <span class="fnb-pill" style="background:{style['bg']};color:{style['text']};">
                        Tier {tid}: {style['label']}
                    </span>
                    <div class="tabular-nums" style="font-size:24px;font-weight:800;color:{PALETTE['text']};margin-top:10px;">
                        {len(sub)} menu
                    </div>
                    <div class="tabular-nums" style="font-size:13px;color:{PALETTE['text_muted']};margin-top:6px;line-height:20px;">
                        Rata-rata harga: <strong style="color:{PALETTE['text']};">{fmt_idr(sub['estimated_price_idr'].mean())}</strong><br>
                        Kalori: {sub['calories'].mean():.0f} kkal &bull; Protein: {sub['proteins'].mean():.1f} g<br>
                        dGizi: {int(sub['health_delta'].min()):+d} s.d. {int(sub['health_delta'].max()):+d}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("#### Cari & Filter Menu")
    f1, f2, f3, f4 = st.columns([1.4, 1.3, 1.2, 1.0], gap="medium")
    with f1:
        query = st.text_input(
            "Cari nama makanan",
            value="",
            placeholder="Contoh: nasi, soto, telur, ayam",
            key="cat_search",
        )
    with f2:
        tier_names = [TIER_STYLES[0]["label"], TIER_STYLES[1]["label"], TIER_STYLES[2]["label"]]
        selected_tiers = st.multiselect(
            "Filter Tier",
            options=tier_names,
            default=tier_names,
            key="cat_tier_filter",
        )
    with f3:
        min_p = int(df["estimated_price_idr"].min())
        max_p = int(df["estimated_price_idr"].max())
        if max_p > min_p:
            price_range = st.slider(
                "Rentang Harga (Rp)",
                min_value=min_p,
                max_value=max_p,
                value=(min_p, max_p),
                step=1000,
                key="cat_price_range",
            )
        else:
            price_range = (min_p, max_p)
    with f4:
        min_protein = st.slider(
            "Minimal Protein (g)",
            min_value=0,
            max_value=int(df["proteins"].max()),
            value=0,
            step=2,
            key="cat_min_protein",
        )

    rice_only = st.checkbox(
        "Hanya tampilkan lauk/sayur yang dipasangkan dengan Nasi Putih (+150 g)",
        value=False,
        key="cat_rice_only",
    )

    filtered = df[
        df["tier_name"].isin(selected_tiers)
        & (df["estimated_price_idr"] >= price_range[0])
        & (df["estimated_price_idr"] <= price_range[1])
        & (df["proteins"] >= min_protein)
    ]
    if query.strip():
        filtered = filtered[
            filtered["name"].str.contains(query.strip(), case=False, na=False, regex=False)
        ]
    if rice_only and "paired_with_rice" in filtered.columns:
        filtered = filtered[filtered["paired_with_rice"].astype(bool)]

    display_df = pd.DataFrame(
        {
            "ID": filtered["menu_id"],
            "Nama Menu": filtered["name"],
            "Tier": filtered["tier_name"],
            "+ Nasi Putih": filtered["paired_with_rice"].map(lambda x: "Ya" if bool(x) else "Tidak"),
            "Harga (Rp)": filtered["estimated_price_idr"].astype(int),
            "Kalori (kkal)": filtered["calories"].round(1),
            "Protein (g)": filtered["proteins"].round(1),
            "Lemak (g)": filtered["fat"].round(1),
            "Karbo (g)": filtered["carbohydrate"].round(1),
            "Skor Gizi": filtered["nutrition_score"].round(1),
            "dGizi": filtered["health_delta"].astype(int),
        }
    )

    st.caption(f"Menampilkan {len(display_df)} dari {len(df)} menu siap makan.")
    st.dataframe(display_df, width="stretch", hide_index=True, height=400)
