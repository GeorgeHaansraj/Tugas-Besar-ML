"""
Shared UI SVG icon loader and reusable Fresh Nutri-Bento HTML component builders.
"""
from __future__ import annotations

import base64
from functools import lru_cache
import html
from pathlib import Path
from typing import Mapping, Optional

import pandas as pd

try:
    from src.ui.styles import PALETTE, STATUS_TONES, TIER_STYLES, fmt_idr
except ImportError:
    from ui.styles import PALETTE, STATUS_TONES, TIER_STYLES, fmt_idr

_REPO_ROOT = Path(__file__).resolve().parents[2]
_ICONS_DIR = _REPO_ROOT / "assets" / "icons"
_MASCOT_DIR = _REPO_ROOT / "assets" / "mascot"

ALLOWED_ICON_NAMES = frozenset(
    {
        "tier-darurat",
        "tier-warteg",
        "tier-sultan",
        "tier-puasa",
        "rice-tag",
        "tag-plus-nasi",
        "slot-pagi",
        "slot-siang",
        "slot-malam",
    }
)

ALLOWED_MASCOT_NAMES = frozenset({"nori-assistant", "nori-float-body"})

TIER_ICON_MAP = {
    0: "tier-darurat",
    1: "tier-warteg",
    2: "tier-sultan",
    "skip": "tier-puasa",
}

SLOT_ICON_MAP = {
    "Pagi": "slot-pagi",
    "Siang": "slot-siang",
    "Malam": "slot-malam",
}


def tier_icon_name(tier_used: Optional[int], skipped: bool = False) -> Optional[str]:
    """Map simulation tier or skip status to an allowlisted SVG icon name."""
    if skipped:
        return TIER_ICON_MAP["skip"]
    if tier_used in (0, 1, 2):
        return TIER_ICON_MAP[int(tier_used)]
    return None


def slot_icon_name(slot_label_text: str) -> Optional[str]:
    """Map meal slot label ('Pagi', 'Siang', 'Malam') to an allowlisted SVG icon name."""
    return SLOT_ICON_MAP.get(str(slot_label_text).strip())


@lru_cache(maxsize=32)
def _load_svg_data_uri(directory: Path, name: str, allowed: frozenset[str]) -> str:
    """Safely read an allowlisted SVG file inside `directory` as base64 data URI."""
    if name not in allowed:
        raise ValueError(f"Nama aset SVG tidak diizinkan: {name!r}")

    root = directory.resolve()
    target = (root / f"{name}.svg").resolve()
    if target.parent != root or not target.is_file():
        raise FileNotFoundError(f"Berkas SVG tidak ditemukan: {target}")

    raw_bytes = target.read_bytes()
    b64 = base64.b64encode(raw_bytes).decode("ascii")
    return f"data:image/svg+xml;base64,{b64}"


def load_icon_data_uri(name: str) -> str:
    """Load an allowlisted UI icon SVG from assets/icons as a data URI."""
    return _load_svg_data_uri(_ICONS_DIR, name, ALLOWED_ICON_NAMES)


def load_mascot_data_uri(name: str) -> str:
    """Load an allowlisted AI assistant mascot SVG from assets/mascot as a data URI."""
    return _load_svg_data_uri(_MASCOT_DIR, name, ALLOWED_MASCOT_NAMES)


def render_icon_img(name: str, size: int = 20, alt: str = "") -> str:
    """Render an allowlisted SVG icon via data-URI <img> safe for Streamlit Markdown."""
    px = max(12, min(64, int(size)))
    uri = load_icon_data_uri(name)
    safe_alt = html.escape(alt, quote=True)
    return (
        f'<img src="{uri}" width="{px}" height="{px}" alt="{safe_alt}" '
        f'style="display:inline-block;vertical-align:middle;flex-shrink:0;" />'
    )


def render_mascot_img(
    name: str = "nori-float-body",
    size: int = 62,
    alt: str = "Asisten AI Nori",
    css_class: str = "fnb-nori-body",
) -> str:
    """Render an allowlisted mascot SVG via <img> safe for Streamlit Markdown."""
    px = max(20, min(140, int(size)))
    uri = load_mascot_data_uri(name)
    safe_alt = html.escape(alt, quote=True)
    safe_cls = html.escape(css_class, quote=True)
    return (
        f'<img class="{safe_cls}" src="{uri}" width="{px}" height="{px}" alt="{safe_alt}" '
        f'style="display:block;flex-shrink:0;" />'
    )


def build_nori_assistant_card_html(
    headline: str,
    advice: str,
    policy_badge: str,
) -> str:
    """Build the floating AI Assistant Nori card matching the FigCraft Page 2 layout."""
    nori_img = render_mascot_img("nori-float-body", size=60, alt="Asisten AI Nori", css_class="fnb-nori-body")
    return (
        f'<div class="fnb-nori-card">'
        f'<div class="fnb-nori-wrap" aria-hidden="true">{nori_img}<div class="fnb-nori-shadow"></div></div>'
        f'<div style="min-width:0;flex:1;">'
        f'<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">'
        f'<span class="fnb-pill" style="background:{PALETTE["primary_soft"]};color:{PALETTE["primary_text"]};">'
        f'Asisten AI Nori</span>'
        f'<span class="fnb-pill" style="background:{PALETTE["surface_alt"]};color:{PALETTE["text_muted"]};">'
        f'{html.escape(policy_badge)}</span></div>'
        f'<div style="font-size:15px;font-weight:700;color:{PALETTE["text"]};margin-top:6px;line-height:20px;">'
        f'{html.escape(headline)}</div>'
        f'<div style="font-size:13px;color:{PALETTE["text_muted"]};margin-top:2px;line-height:19px;">'
        f'{html.escape(advice)}</div>'
        f'</div></div>'
    )


def render_plus_nasi_pill() -> str:
    """Render the '+Nasi Putih' badge with the exported FigCraft rice icon."""
    rice_img = render_icon_img("rice-tag", size=16, alt="")
    return (
        f'<span class="fnb-pill" style="background:{PALETTE["primary_soft"]};'
        f'color:{PALETTE["primary_text"]};border:1px solid {PALETTE["primary"]};">'
        f'{rice_img}<span>+Nasi Putih</span></span>'
    )


def build_event_timeline_html(df_hist: pd.DataFrame, enable_events: bool) -> str:
    """Build compact timeline pills for mid-month Kiriman and Pengeluaran Mendadak events."""
    if df_hist is None or df_hist.empty:
        return ""

    has_cols = {"day", "event_kiriman", "event_pengeluaran"}.issubset(set(df_hist.columns))
    if not has_cols:
        return ""

    pills: list[str] = []
    ok_bg, ok_fg = STATUS_TONES["success"]
    warn_bg, warn_fg = STATUS_TONES["warning"]

    for row in df_hist.itertuples():
        day_num = int(row.day)
        kiriman = float(getattr(row, "event_kiriman", 0.0) or 0.0)
        pengeluaran = float(getattr(row, "event_pengeluaran", 0.0) or 0.0)
        if kiriman > 0:
            label = html.escape(f"+Kiriman H{day_num}: +{fmt_idr(kiriman)}", quote=True)
            pills.append(
                f'<span class="fnb-event-pill" style="background:{ok_bg};color:{ok_fg};">{label}</span>'
            )
        if pengeluaran > 0:
            label = html.escape(f"-Pengeluaran H{day_num}: -{fmt_idr(pengeluaran)}", quote=True)
            pills.append(
                f'<span class="fnb-event-pill" style="background:{warn_bg};color:{warn_fg};">{label}</span>'
            )

    if not pills:
        if not enable_events:
            return ""
        return (
            f'<div class="fnb-event-strip" style="font-size:12px;color:{PALETTE["text_muted"]};">'
            f'<span>Event Acak Aktif: belum ada kiriman maupun pengeluaran mendadak tercatat.</span>'
            f'</div>'
        )

    return (
        f'<div class="fnb-event-strip">'
        f'<span style="font-size:12px;font-weight:700;color:{PALETTE["text_muted"]};">Riwayat Event:</span>'
        f'{"".join(pills)}</div>'
    )


def build_agent_legend_html(
    mean_prices: Optional[Mapping[int, float]] = None,
    mean_deltas: Optional[Mapping[int, float]] = None,
) -> str:
    """Build a concise 3-tier & RL decision-signal legend without Markdown block indentation."""
    fallback_prices = {0: 8_500.0, 1: 19_917.0, 2: 33_500.0}
    fallback_deltas = {0: -2.0, 1: 2.5, 2: 5.5}

    tier_cards_spec = [
        (0, "Tier 0: Mode Darurat", "Hemat biaya saat saldo menipis; pemakaian beruntun perlu diwaspadai."),
        (1, "Tier 1: Mode Warteg", "Pilihan utama penyeimbang porsi harian antara biaya dan skor gizi."),
        (2, "Tier 2: Mode Sehat / Sultan", "Meningkatkan atau memulihkan skor gizi cepat ketika pace anggaran surplus."),
    ]

    cards: list[str] = []
    for tid, title, desc in tier_cards_spec:
        style = TIER_STYLES[tid]
        icon_name = tier_icon_name(tid, skipped=False)
        icon_html = render_icon_img(icon_name, size=24, alt="") if icon_name else ""
        price_val = float((mean_prices or {}).get(tid, fallback_prices[tid]))
        delta_val = float((mean_deltas or {}).get(tid, fallback_deltas[tid]))
        cards.append(
            f'<div class="fnb-legend-card">'
            f'<div style="display:flex;align-items:center;gap:8px;">{icon_html}'
            f'<span class="fnb-pill" style="background:{style["bg"]};color:{style["text"]};">'
            f'{html.escape(title)}</span></div>'
            f'<div class="tabular-nums" style="font-size:13px;font-weight:700;color:{PALETTE["text"]};margin-top:8px;">'
            f'Rata-rata {fmt_idr(price_val)} &bull; dGizi {delta_val:+.1f}</div>'
            f'<div style="font-size:12px;color:{PALETTE["text_muted"]};margin-top:4px;line-height:18px;">'
            f'{html.escape(desc)}</div></div>'
        )

    signals = (
        f'<div style="margin-top:12px;padding:12px 14px;border-radius:12px;background:{PALETTE["surface_alt"]};'
        f'font-size:13px;line-height:20px;color:{PALETTE["text"]};">'
        f'<strong>3 Sinyal Keputusan Agen RL:</strong><br>'
        f'&bull; <strong>Budget Pacing Ratio (<code>obs[4]</code>):</strong> membandingkan sisa saldo per sisa waktu makan terhadap rata-rata harga Warteg.<br>'
        f'&bull; <strong>Skor Gizi vs Batas Aman (50):</strong> saat skor mendekati atau di bawah batas aman, agen memprioritaskan pemulihan gizi.<br>'
        f'&bull; <strong>Action Masking (<code>MaskablePPO</code>):</strong> menutup tier yang melebihi sisa saldo agar agen tidak memilih aksi mustahil.'
        f'</div>'
    )
    return f'<div class="fnb-legend-grid">{"".join(cards)}</div>{signals}'
