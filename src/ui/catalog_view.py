"""
Tab 4: Interactive Menu Catalog Explorer consuming data/menu_catalog_clean.csv.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

try:
    from src.backend import load_catalog_df
    from src.ui.components import render_icon_img, render_plus_nasi_pill, tier_icon_name
    from src.ui.styles import PALETTE, TIER_STYLES, fmt_idr
except ImportError:
    from backend import load_catalog_df
    from ui.components import render_icon_img, render_plus_nasi_pill, tier_icon_name
    from ui.styles import PALETTE, TIER_STYLES, fmt_idr


def render_catalog_view() -> None:
    """Render Tab 4: Searchable and filterable student meal catalog explorer."""
    df = load_catalog_df(exclude_raw=False)
    required_cols = {
        "menu_id",
        "name",
        "tier_id",
        "tier_name",
        "estimated_price_idr",
        "calories",
        "proteins",
        "fat",
        "carbohydrate",
        "nutrition_score",
        "health_delta",
    }
    if df.empty or not required_cols.issubset(set(df.columns)):
        st.info("Katalog menu belum tersedia, kosong, atau format kolom tidak sesuai.")
        return

    st.markdown("#### Ringkasan Katalog per Tier")
    cols = st.columns(3, gap="medium")
    for tid, col in zip((0, 1, 2), cols):
        sub = df[df["tier_id"] == tid]
        style = TIER_STYLES[tid]
        with col:
            if sub.empty:
                detail_html = (
                    f"<div style='font-size:13px;color:{PALETTE['text_muted']};margin-top:6px;'>"
                    f"Belum ada item pada tier ini.</div>"
                )
            else:
                detail_html = (
                    f"<div class='tabular-nums' style='font-size:13px;color:{PALETTE['text_muted']};margin-top:6px;line-height:20px;'>"
                    f"Rata-rata harga: <strong style='color:{PALETTE['text']};'>{fmt_idr(sub['estimated_price_idr'].mean())}</strong><br>"
                    f"Kalori: {sub['calories'].mean():.0f} kkal &bull; Protein: {sub['proteins'].mean():.1f} g<br>"
                    f"dGizi: {int(sub['health_delta'].min()):+d} s.d. {int(sub['health_delta'].max()):+d}"
                    f"</div>"
                )
            t_icon_key = tier_icon_name(tid, skipped=False)
            t_icon_html = render_icon_img(t_icon_key, size=24, alt="") if t_icon_key else ""
            st.markdown(
                f'<div class="fnb-card" style="padding:16px 18px;">'
                f'<div style="display:flex;align-items:center;gap:8px;">{t_icon_html}'
                f'<span class="fnb-pill" style="background:{style["bg"]};color:{style["text"]};">'
                f'Tier {tid}: {style["label"]}</span></div>'
                f'<div class="tabular-nums" style="font-size:24px;font-weight:800;color:{PALETTE["text"]};margin-top:10px;">'
                f'{len(sub)} menu</div>'
                f'{detail_html}</div>',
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
        max_prot = int(df["proteins"].max()) if not df["proteins"].empty else 0
        if max_prot > 0:
            min_protein = st.slider(
                "Minimal Protein (g)",
                min_value=0,
                max_value=max_prot,
                value=0,
                step=1 if max_prot < 4 else 2,
                key="cat_min_protein",
            )
        else:
            min_protein = 0
            st.caption("Minimal Protein: 0 g")

    has_rice_col = "paired_with_rice" in df.columns
    st.markdown(
        f'<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin:4px 0 6px 0;">'
        f'{render_plus_nasi_pill()}'
        f'<span style="font-size:12px;color:{PALETTE["text_muted"]};">'
        f'Menandai lauk atau sayur yang otomatis dipasangkan dengan 150 g Nasi Putih.</span></div>',
        unsafe_allow_html=True,
    )
    rice_only = st.checkbox(
        "Hanya tampilkan lauk/sayur yang dipasangkan dengan Nasi Putih (+150 g)",
        value=False,
        disabled=not has_rice_col,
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
            filtered["name"].astype(str).str.contains(query.strip(), case=False, na=False, regex=False)
        ]
    if rice_only and has_rice_col:
        filtered = filtered[filtered["paired_with_rice"].astype(bool)]

    rice_series = (
        filtered["paired_with_rice"].map(lambda x: "Ya" if bool(x) else "Tidak")
        if has_rice_col
        else pd.Series(["Tidak"] * len(filtered), index=filtered.index)
    )

    display_df = pd.DataFrame(
        {
            "ID": filtered["menu_id"],
            "Nama Menu": filtered["name"],
            "Tier": filtered["tier_name"],
            "+ Nasi Putih": rice_series,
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
