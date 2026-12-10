"""
Fresh Nutri-Bento (Yazio-Inspired Calm Wellness) design tokens and CSS helpers for Streamlit.
"""
from __future__ import annotations

import streamlit as st

PALETTE = {
    "primary": "#1DB954",
    "primary_hover": "#17A349",
    "primary_action": "#12873E",
    "primary_action_hover": "#0F7434",
    "primary_soft": "#E8F8EE",
    "primary_text": "#0F7434",
    "forest": "#1B5E3A",
    "secondary": "#FF7A45",
    "secondary_soft": "#FFF1EA",
    "teal": "#1F9EA8",
    "bg": "#F7F8F6",
    "surface": "#FFFFFF",
    "surface_alt": "#F0F2EF",
    "border": "#E4E7E3",
    "text": "#1B2420",
    "text_muted": "#66726B",
    "text_on_primary": "#FFFFFF",
    "success": "#1DB954",
    "warning": "#F5A524",
    "warning_soft": "#FFF4DC",
    "error": "#E5484D",
    "error_soft": "#FDECEC",
    "info": "#3B82F6",
    "info_soft": "#E8F0FE",
}

MACROS = {
    "carbs": "#FFB020",
    "protein": "#4C8DFF",
    "fat": "#FF6B6B",
}

TIER_STYLES = {
    0: {
        "label": "Mode Darurat",
        "color": "#F5A524",
        "text": "#92400E",
        "bg": "#FFF4DC",
    },
    1: {
        "label": "Mode Warteg",
        "color": "#1DB954",
        "text": "#0F7434",
        "bg": "#E8F8EE",
    },
    2: {
        "label": "Mode Sehat / Sultan",
        "color": "#1B5E3A",
        "text": "#1B5E3A",
        "bg": "#E8F8EE",
    },
    "skip": {
        "label": "Puasa (Saldo Habis)",
        "color": "#E5484D",
        "text": "#B91C1C",
        "bg": "#FDECEC",
    },
}

_CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --color-primary: #1DB954;
    --color-primary-hover: #17A349;
    --color-primary-action: #12873E;
    --color-primary-action-hover: #0F7434;
    --color-primary-soft: #E8F8EE;
    --color-primary-text: #0F7434;
    --color-forest: #1B5E3A;
    --color-secondary: #FF7A45;
    --color-secondary-soft: #FFF1EA;
    --color-teal: #1F9EA8;
    --color-bg: #F7F8F6;
    --color-surface: #FFFFFF;
    --color-surface-alt: #F0F2EF;
    --color-border: #E4E7E3;
    --color-text: #1B2420;
    --color-text-muted: #66726B;
    --color-text-on-primary: #FFFFFF;
    --macro-carbs: #FFB020;
    --macro-protein: #4C8DFF;
    --macro-fat: #FF6B6B;
    --color-success: #1DB954;
    --color-warning: #F5A524;
    --color-warning-soft: #FFF4DC;
    --color-error: #E5484D;
    --color-error-soft: #FDECEC;
    --color-info: #3B82F6;
    --color-info-soft: #E8F0FE;

    --radius-sm: 8px;
    --radius-md: 12px;
    --radius-lg: 20px;
    --radius-xl: 28px;
    --radius-full: 9999px;

    --shadow-card: 0 1px 2px rgba(16, 24, 20, 0.04), 0 4px 16px rgba(16, 24, 20, 0.06);
    --shadow-raised: 0 8px 24px rgba(16, 24, 20, 0.10);
}

html, body, [class*="css"], .stApp {
    font-family: 'Plus Jakarta Sans', 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif;
    color: var(--color-text);
    background-color: var(--color-bg);
}

.block-container {
    max-width: 1120px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

.tabular-nums,
[data-testid="stMetricValue"],
[data-testid="stMetricDelta"] {
    font-variant-numeric: tabular-nums;
}

.fnb-card {
    background-color: var(--color-surface);
    border-radius: var(--radius-lg);
    padding: 20px;
    box-shadow: var(--shadow-card);
    transition: transform 180ms ease-out, box-shadow 180ms ease-out;
}

.fnb-card:hover {
    transform: translateY(-2px);
    box-shadow: var(--shadow-raised);
}

[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: var(--color-surface);
    border: none !important;
    border-radius: var(--radius-lg);
    box-shadow: var(--shadow-card);
    padding: 14px 16px;
}

.fnb-hero {
    background: var(--color-forest);
    color: var(--color-text-on-primary);
    border-radius: var(--radius-xl);
    padding: 24px 28px;
    box-shadow: var(--shadow-card);
}

.fnb-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 12px;
    border-radius: var(--radius-full);
    font-size: 12px;
    font-weight: 600;
    line-height: 16px;
}

.fnb-macro-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: var(--radius-sm);
    background-color: var(--color-surface-alt);
    color: var(--color-text);
    font-size: 12px;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
}

.stButton > button {
    min-height: 44px;
    border-radius: var(--radius-full);
    font-weight: 600;
    transition: background-color 160ms ease-out, transform 100ms ease-out;
}

.stButton > button[kind="primary"] {
    background-color: var(--color-primary-action);
    color: var(--color-text-on-primary);
    border: none;
}

.stButton > button[kind="primary"]:hover {
    background-color: var(--color-primary-action-hover);
}

.stButton > button:disabled {
    background-color: var(--color-surface-alt);
    color: var(--color-text-muted);
    box-shadow: none;
}

.stButton > button:focus-visible,
[data-baseweb="select"] > div:focus-within,
input:focus-visible {
    outline: 2px solid var(--color-primary);
    outline-offset: 2px;
}
</style>
"""


STATUS_TONES = {
    "success": (PALETTE["primary_soft"], PALETTE["primary_text"]),
    "warning": (PALETTE["warning_soft"], "#92400E"),
    "error": (PALETTE["error_soft"], "#B91C1C"),
    "info": (PALETTE["info_soft"], "#1D4ED8"),
}


def fmt_idr(value: float) -> str:
    """Format numeric currency in Indonesian Rupiah style without decimal clutter."""
    return f"Rp{value:,.0f}".replace(",", ".")


def inject_styles() -> None:
    """Inject Fresh Nutri-Bento (Yazio-inspired) CSS tokens into the Streamlit app."""
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)
