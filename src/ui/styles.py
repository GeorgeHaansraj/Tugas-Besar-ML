"""
Fresh Nutri-Bento (Yazio-Inspired Calm Wellness) design tokens and CSS helpers for Streamlit.
"""  # Mendokumentasikan modul token desain, gaya CSS global, dan helper pemformatan untuk UI Streamlit.
from __future__ import annotations  # Mengaktifkan penundaan evaluasi anotasi tipe Python.

import streamlit as st  # Mengimpor Streamlit untuk menyuntikkan blok CSS kustom ke halaman aplikasi.

PALETTE = {  # Mendefinisikan palet warna utama tema Fresh Nutri-Bento untuk seluruh komponen UI.
    "primary": "#1DB954",  # Menetapkan warna hijau utama untuk aksen dan status positif.
    "primary_hover": "#17A349",  # Menetapkan warna hijau saat kursor diarahkan ke elemen utama.
    "primary_action": "#12873E",  # Menetapkan warna hijau gelap ber kontras tinggi untuk tombol aksi utama.
    "primary_action_hover": "#0F7434",  # Menetapkan warna hover tombol aksi utama agar lebih gelap.
    "primary_soft": "#E8F8EE",  # Menetapkan latar belakang hijau lembut untuk badge dan banner positif.
    "primary_text": "#0F7434",  # Menetapkan warna teks hijau tua agar terbaca di atas latar hijau lembut.
    "forest": "#1B5E3A",  # Menetapkan warna hijau hutan gelap untuk hero card simulator.
    "secondary": "#FF7A45",  # Menetapkan warna aksen oranye hangat sekunder.
    "secondary_soft": "#FFF1EA",  # Menetapkan latar belakang oranye lembut.
    "teal": "#1F9EA8",  # Menetapkan warna biru-hijau teal untuk garis saldo dan seri pembanding.
    "bg": "#F7F8F6",  # Menetapkan warna latar belakang kanvas aplikasi yang netral dan hangat.
    "surface": "#FFFFFF",  # Menetapkan warna permukaan kartu putih bersih.
    "surface_alt": "#F0F2EF",  # Menetapkan warna permukaan alternatif untuk chip, badge netral, dan track bar.
    "border": "#E4E7E3",  # Menetapkan warna garis batas tipis antar elemen dan grid grafik.
    "text": "#1B2420",  # Menetapkan warna teks utama gelap ber kontras tinggi.
    "text_muted": "#66726B",  # Menetapkan warna teks sekunder untuk keterangan dan label pendamping.
    "text_on_primary": "#FFFFFF",  # Menetapkan warna teks putih di atas latar primer atau hero gelap.
    "success": "#1DB954",  # Menetapkan warna semantik untuk status berhasil.
    "warning": "#F5A524",  # Menetapkan warna semantik kuning-amber untuk status waspada.
    "warning_soft": "#FFF4DC",  # Menetapkan latar belakang lembut untuk notifikasi peringatan.
    "error": "#E5484D",  # Menetapkan warna semantik merah untuk status kritis atau puasa.
    "error_soft": "#FDECEC",  # Menetapkan latar belakang merah lembut untuk kartu atau badge peringatan kritis.
    "info": "#3B82F6",  # Menetapkan warna semantik biru untuk pesan informatif.
    "info_soft": "#E8F0FE",  # Menetapkan latar belakang biru lembut untuk kotak informasi.
}

MACROS = {  # Mendefinisikan kode warna konsisten untuk tiga makronutrisi utama.
    "carbs": "#FFB020",  # Menetapkan warna kuning keemasan untuk karbohidrat.
    "protein": "#4C8DFF",  # Menetapkan warna biru untuk protein.
    "fat": "#FF6B6B",  # Menetapkan warna merah koral untuk lemak.
}

TIER_STYLES = {  # Memetakan setiap kategori tier makan dan status puasa ke label serta skema warnanya.
    0: {  # Menetapkan gaya visual untuk Tier 0 (Mode Darurat).
        "label": "Mode Darurat",  # Memberikan label nama untuk Tier 0.
        "color": "#F5A524",  # Menetapkan warna aksen amber untuk Mode Darurat.
        "text": "#92400E",  # Menetapkan warna teks cokelat-amber kontras tinggi pada badge Tier 0.
        "bg": "#FFF4DC",  # Menetapkan latar belakang lembut untuk badge dan sel kalender Mode Darurat.
    },
    1: {  # Menetapkan gaya visual untuk Tier 1 (Mode Warteg).
        "label": "Mode Warteg",  # Memberikan label nama untuk Tier 1.
        "color": "#1DB954",  # Menetapkan warna aksen hijau untuk Mode Warteg.
        "text": "#0F7434",  # Menetapkan warna teks hijau tua pada badge Tier 1.
        "bg": "#E8F8EE",  # Menetapkan latar belakang hijau lembut untuk badge Mode Warteg.
    },
    2: {  # Menetapkan gaya visual untuk Tier 2 (Mode Sehat / Sultan).
        "label": "Mode Sehat / Sultan",  # Memberikan label nama untuk Tier 2.
        "color": "#1B5E3A",  # Menetapkan warna aksen hijau hutan tua untuk Mode Sehat / Sultan.
        "text": "#1B5E3A",  # Menetapkan warna teks hijau hutan pada badge Tier 2.
        "bg": "#E8F8EE",  # Menetapkan latar belakang hijau lembut untuk badge Mode Sehat / Sultan.
    },
    "skip": {  # Menetapkan gaya visual untuk status Puasa ketika saldo tidak mencukupi.
        "label": "Puasa (Saldo Habis)",  # Memberikan label keterangan status puasa.
        "color": "#E5484D",  # Menetapkan warna aksen merah untuk kondisi puasa.
        "text": "#B91C1C",  # Menetapkan warna teks merah tua pada badge status puasa.
        "bg": "#FDECEC",  # Menetapkan latar belakang merah lembut untuk badge dan sel puasa.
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

[data-testid="stMetricValue"] {
    font-size: clamp(1.3rem, 1.85vw, 1.8rem);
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

.fnb-pace-box {
    margin-top: 14px;
    padding: 12px 14px;
    border-radius: var(--radius-md);
    background: rgba(255, 255, 255, 0.12);
}

.fnb-pace-track {
    position: relative;
    height: 8px;
    width: 100%;
    border-radius: var(--radius-full);
    background: rgba(255, 255, 255, 0.22);
    overflow: hidden;
    margin-top: 8px;
}

.fnb-pace-fill {
    height: 100%;
    border-radius: var(--radius-full);
}

.fnb-pace-ref {
    position: absolute;
    top: 0;
    bottom: 0;
    left: 66.7%;
    width: 2px;
    background: rgba(255, 255, 255, 0.85);
}

.fnb-streak-row {
    display: flex;
    align-items: center;
    gap: 6px;
    margin-top: 4px;
    flex-wrap: wrap;
}

.fnb-streak-dot {
    width: 10px;
    height: 10px;
    border-radius: var(--radius-full);
    background-color: var(--color-surface-alt);
    border: 1px solid var(--color-border);
    display: inline-block;
}

.fnb-streak-dot--on {
    background-color: var(--color-warning);
    border-color: #92400E;
}

.fnb-cal-legend {
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    align-items: center;
    margin: 8px 0 12px 0;
    font-size: 12px;
    font-weight: 600;
    color: var(--color-text);
}

.fnb-cal-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(92px, 1fr));
    gap: 8px;
}

.fnb-cal-cell {
    border-radius: var(--radius-md);
    padding: 8px 10px;
    font-variant-numeric: tabular-nums;
    display: flex;
    flex-direction: column;
    gap: 4px;
    border: 1px solid var(--color-border);
}

.fnb-event-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
    margin-top: 8px;
}

.fnb-event-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 12px;
    border-radius: var(--radius-full);
    font-size: 12px;
    font-weight: 600;
    line-height: 16px;
    font-variant-numeric: tabular-nums;
}

.fnb-legend-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 12px;
    margin-top: 8px;
}

.fnb-legend-card {
    background-color: var(--color-surface);
    border-radius: 16px;
    padding: 14px 16px;
    border: 1px solid var(--color-border);
}

@keyframes fnb-nori-float {
    0%, 100% {
        transform: translateY(0px);
    }
    50% {
        transform: translateY(-5px);
    }
}

@keyframes fnb-nori-shadow-pulse {
    0%, 100% {
        transform: scaleX(1);
        opacity: 0.16;
    }
    50% {
        transform: scaleX(0.84);
        opacity: 0.09;
    }
}

.fnb-nori-card {
    background-color: var(--color-surface);
    border-radius: var(--radius-lg);
    padding: 14px 18px;
    box-shadow: var(--shadow-card);
    display: flex;
    align-items: center;
    gap: 16px;
    margin-top: 12px;
}

.fnb-nori-wrap {
    position: relative;
    width: 68px;
    height: 70px;
    flex-shrink: 0;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: flex-start;
}

.fnb-nori-body {
    animation: fnb-nori-float 2.6s ease-in-out infinite;
    display: block;
}

.fnb-nori-shadow {
    width: 34px;
    height: 6px;
    border-radius: var(--radius-full);
    background-color: var(--color-text);
    opacity: 0.16;
    margin-top: -2px;
    animation: fnb-nori-shadow-pulse 2.6s ease-in-out infinite;
}

@media (prefers-reduced-motion: reduce) {
    .fnb-nori-body,
    .fnb-nori-shadow {
        animation: none;
    }
}
</style>
"""  # Menyimpan blok gaya CSS global Fresh Nutri-Bento untuk disuntikkan ke halaman Streamlit.


STATUS_TONES = {  # Memetakan kategori status notifikasi menjadi pasangan warna (latar, teks).
    "success": (PALETTE["primary_soft"], PALETTE["primary_text"]),  # Menetapkan pasangan warna hijau untuk status sukses.
    "warning": (PALETTE["warning_soft"], "#92400E"),  # Menetapkan pasangan warna kuning-amber untuk status peringatan.
    "error": (PALETTE["error_soft"], "#B91C1C"),  # Menetapkan pasangan warna merah untuk status galat atau kritis.
    "info": (PALETTE["info_soft"], "#1D4ED8"),  # Menetapkan pasangan warna biru untuk status informasi.
}


def fmt_idr(value: float) -> str:  # Mendefinisikan helper pemformat angka nominal menjadi string Rupiah Indonesia.
    """Format numeric currency in Indonesian Rupiah style without decimal clutter."""
    return f"Rp{value:,.0f}".replace(",", ".")  # Memformat angka bulat dengan pemisah ribuan titik dan awalan Rp.


def inject_styles() -> None:  # Mendefinisikan fungsi penyuntik CSS global tema Fresh Nutri-Bento ke Streamlit.
    """Inject Fresh Nutri-Bento (Yazio-inspired) CSS tokens into the Streamlit app."""
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)  # Merender blok <style> HTML secara langsung ke dokumen Streamlit.
