"""
Shared UI SVG icon loader and reusable Fresh Nutri-Bento HTML component builders.
"""  # Mendokumentasikan modul pemuat ikon SVG aman dan pembangun komponen HTML Fresh Nutri-Bento.
from __future__ import annotations  # Mengaktifkan penundaan evaluasi anotasi tipe Python.

import base64  # Mengimpor modul base64 untuk menyandikan isi SVG menjadi data URI.
from functools import lru_cache  # Mengimpor dekorator lru_cache agar pembacaan berkas SVG dari disk di-cache.
import html  # Mengimpor modul html untuk melakukan escaping teks dinamis agar aman dari injeksi HTML.
from pathlib import Path  # Mengimpor kelas Path untuk membangun dan memvalidasi lokasi berkas aset.
from typing import Mapping, Optional  # Mengimpor tipe Mapping dan Optional untuk anotasi parameter fungsi.

import pandas as pd  # Mengimpor pandas untuk membaca DataFrame riwayat pada timeline event.

try:  # Memulai blok impor dari namespace src.ui saat dijalankan dari root repositori.
    from src.ui.styles import PALETTE, STATUS_TONES, TIER_STYLES, fmt_idr  # Mengimpor palet warna, gaya tier, dan pemformat Rupiah dari styles.
except ImportError:  # Menangani impor relatif ketika aplikasi dijalankan dari dalam folder src.
    from ui.styles import PALETTE, STATUS_TONES, TIER_STYLES, fmt_idr  # Mengimpor token gaya dan pemformat Rupiah melalui namespace ui.

_REPO_ROOT = Path(__file__).resolve().parents[2]  # Menentukan path absolut root repositori dari lokasi modul ini.
_ICONS_DIR = _REPO_ROOT / "assets" / "icons"  # Menentukan direktori penyimpanan aset ikon SVG.
_MASCOT_DIR = _REPO_ROOT / "assets" / "mascot"  # Menentukan direktori penyimpanan aset SVG maskot asisten Nori.

ALLOWED_ICON_NAMES = frozenset(  # Mendefinisikan daftar putih nama berkas ikon SVG yang diizinkan untuk dimuat.
    {
        "tier-darurat",  # Mengizinkan ikon SVG untuk Tier 0 Mode Darurat.
        "tier-warteg",  # Mengizinkan ikon SVG untuk Tier 1 Mode Warteg.
        "tier-sultan",  # Mengizinkan ikon SVG untuk Tier 2 Mode Sehat/Sultan.
        "tier-puasa",  # Mengizinkan ikon SVG untuk status Puasa.
        "rice-tag",  # Mengizinkan ikon SVG mangkuk nasi untuk badge +Nasi Putih.
        "tag-plus-nasi",  # Mengizinkan ikon SVG penanda tag tambah nasi.
        "slot-pagi",  # Mengizinkan ikon SVG untuk slot makan Pagi.
        "slot-siang",  # Mengizinkan ikon SVG untuk slot makan Siang.
        "slot-malam",  # Mengizinkan ikon SVG untuk slot makan Malam.
    }
)

ALLOWED_MASCOT_NAMES = frozenset({"nori-assistant", "nori-float-body"})  # Mendefinisikan daftar putih nama berkas SVG maskot Nori yang diizinkan.

TIER_ICON_MAP = {  # Memetakan kode tier atau status skip ke nama berkas ikon SVG yang sesuai.
    0: "tier-darurat",  # Memetakan Tier 0 ke ikon tier-darurat.
    1: "tier-warteg",  # Memetakan Tier 1 ke ikon tier-warteg.
    2: "tier-sultan",  # Memetakan Tier 2 ke ikon tier-sultan.
    "skip": "tier-puasa",  # Memetakan status puasa ke ikon tier-puasa.
}

SLOT_ICON_MAP = {  # Memetakan label waktu makan menjadi nama berkas ikon SVG slot makan.
    "Pagi": "slot-pagi",  # Memetakan slot Pagi ke ikon slot-pagi.
    "Siang": "slot-siang",  # Memetakan slot Siang ke ikon slot-siang.
    "Malam": "slot-malam",  # Memetakan slot Malam ke ikon slot-malam.
}


def tier_icon_name(tier_used: Optional[int], skipped: bool = False) -> Optional[str]:  # Mendefinisikan fungsi pencari nama ikon berdasarkan tier atau status puasa.
    """Map simulation tier or skip status to an allowlisted SVG icon name."""
    if skipped:  # Memeriksa apakah waktu makan dilewati sebagai puasa.
        return TIER_ICON_MAP["skip"]  # Mengembalikan nama ikon untuk status puasa.
    if tier_used in (0, 1, 2):  # Memeriksa apakah kode tier bernilai valid (0, 1, atau 2).
        return TIER_ICON_MAP[int(tier_used)]  # Mengembalikan nama ikon sesuai indeks tier terpakai.
    return None  # Mengembalikan None jika tier tidak diketahui atau belum dipilih.


def slot_icon_name(slot_label_text: str) -> Optional[str]:  # Mendefinisikan fungsi pencari nama ikon berdasarkan label waktu makan.
    """Map meal slot label ('Pagi', 'Siang', 'Malam') to an allowlisted SVG icon name."""
    return SLOT_ICON_MAP.get(str(slot_label_text).strip())  # Mengambil nama ikon slot setelah menormalisasi spasi tepi pada label.


@lru_cache(maxsize=32)  # Meng-cache data URI SVG di memori agar berkas tidak dibaca berulang dari disk.
def _load_svg_data_uri(directory: Path, name: str, allowed: frozenset[str]) -> str:  # Mendefinisikan fungsi internal pembaca berkas SVG dengan validasi allowlist dan path traversal.
    """Safely read an allowlisted SVG file inside `directory` as base64 data URI."""
    if name not in allowed:  # Memastikan nama aset yang diminta terdaftar di allowlist.
        raise ValueError(f"Nama aset SVG tidak diizinkan: {name!r}")  # Menolak permintaan aset yang tidak termasuk daftar putih.

    root = directory.resolve()  # Menormalisasi path absolut direktori aset induk.
    target = (root / f"{name}.svg").resolve()  # Menyusun dan menormalisasi path absolut berkas SVG target.
    if target.parent != root or not target.is_file():  # Memastikan berkas berada tepat di dalam direktori root dan benar-benar ada.
        raise FileNotFoundError(f"Berkas SVG tidak ditemukan: {target}")  # Melempar galat jika path keluar dari root atau berkas tidak ditemukan.

    raw_bytes = target.read_bytes()  # Membaca isi mentah berkas SVG sebagai bytes.
    b64 = base64.b64encode(raw_bytes).decode("ascii")  # Menyandikan bytes SVG ke string base64 ASCII.
    return f"data:image/svg+xml;base64,{b64}"  # Mengembalikan string data URI SVG yang siap disematkan di tag <img>.


def load_icon_data_uri(name: str) -> str:  # Mendefinisikan fungsi publik pemuat data URI untuk ikon UI.
    """Load an allowlisted UI icon SVG from assets/icons as a data URI."""
    return _load_svg_data_uri(_ICONS_DIR, name, ALLOWED_ICON_NAMES)  # Memanggil loader SVG aman untuk direktori assets/icons.


def load_mascot_data_uri(name: str) -> str:  # Mendefinisikan fungsi publik pemuat data URI untuk maskot Nori.
    """Load an allowlisted AI assistant mascot SVG from assets/mascot as a data URI."""
    return _load_svg_data_uri(_MASCOT_DIR, name, ALLOWED_MASCOT_NAMES)  # Memanggil loader SVG aman untuk direktori assets/mascot.


def render_icon_img(name: str, size: int = 20, alt: str = "") -> str:  # Mendefinisikan fungsi pembentuk tag <img> HTML untuk ikon UI.
    """Render an allowlisted SVG icon via data-URI <img> safe for Streamlit Markdown."""
    px = max(12, min(64, int(size)))  # Membatasi ukuran piksel ikon pada rentang aman 12 sampai 64 piksel.
    uri = load_icon_data_uri(name)  # Mengambil data URI base64 dari berkas ikon SVG.
    safe_alt = html.escape(alt, quote=True)  # Melakukan escaping teks atribut alt agar aman dari karakter HTML khusus.
    return (  # Mengembalikan string HTML tag <img> bergaya inline untuk ikon.
        f'<img src="{uri}" width="{px}" height="{px}" alt="{safe_alt}" '  # Menyusun atribut sumber, dimensi, dan teks alternatif ikon.
        f'style="display:inline-block;vertical-align:middle;flex-shrink:0;" />'  # Menyusun gaya tata letak inline agar sejajar dengan teks.
    )


def render_mascot_img(  # Mendefinisikan fungsi pembentuk tag <img> HTML untuk maskot asisten AI Nori.
    name: str = "nori-float-body",  # Menetapkan nama berkas SVG maskot bawaan.
    size: int = 62,  # Menetapkan ukuran bawaan maskot sebesar 62 piksel.
    alt: str = "Asisten AI Nori",  # Menetapkan teks alternatif bawaan untuk aksesibilitas.
    css_class: str = "fnb-nori-body",  # Menetapkan kelas CSS animasi mengambang bawaan.
) -> str:
    """Render an allowlisted mascot SVG via <img> safe for Streamlit Markdown."""
    px = max(20, min(140, int(size)))  # Membatasi ukuran maskot pada rentang 20 sampai 140 piksel.
    uri = load_mascot_data_uri(name)  # Mengambil data URI base64 dari berkas SVG maskot.
    safe_alt = html.escape(alt, quote=True)  # Melakukan escaping atribut alt agar aman di HTML.
    safe_cls = html.escape(css_class, quote=True)  # Melakukan escaping nama kelas CSS sebelum disisipkan ke tag.
    return (  # Mengembalikan string HTML tag <img> maskot Nori.
        f'<img class="{safe_cls}" src="{uri}" width="{px}" height="{px}" alt="{safe_alt}" '  # Menyusun kelas, sumber data URI, dimensi, dan alt maskot.
        f'style="display:block;flex-shrink:0;" />'  # Memastikan gambar tampil sebagai blok yang tidak menyusut di flex container.
    )


def build_nori_assistant_card_html(  # Mendefinisikan pembangun HTML kartu asisten AI Nori untuk tab Live Simulator.
    headline: str,  # Menerima teks judul saran kontekstual dari asisten Nori.
    advice: str,  # Menerima teks rincian saran strategi makan atau keuangan.
    policy_badge: str,  # Menerima label agen atau model yang sedang aktif dipakai.
) -> str:
    """Build the floating AI Assistant Nori card matching the FigCraft Page 2 layout."""
    nori_img = render_mascot_img("nori-float-body", size=60, alt="Asisten AI Nori", css_class="fnb-nori-body")  # Merender tag <img> maskot Nori berukuran 60 piksel dengan animasi melayang.
    return (  # Mengembalikan string HTML kartu asisten Nori lengkap dengan badge dan pesan saran.
        f'<div class="fnb-nori-card">'  # Membuka kontainer kartu asisten Nori.
        f'<div class="fnb-nori-wrap" aria-hidden="true">{nori_img}<div class="fnb-nori-shadow"></div></div>'  # Menampilkan maskot mengambang beserta bayangan animasinya.
        f'<div style="min-width:0;flex:1;">'  # Membuka kolom teks fleksibel di sebelah maskot.
        f'<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">'  # Membuka baris badge identitas asisten dan policy aktif.
        f'<span class="fnb-pill" style="background:{PALETTE["primary_soft"]};color:{PALETTE["primary_text"]};">'  # Membuka pill label Asisten AI Nori berwarna hijau lembut.
        f'Asisten AI Nori</span>'  # Menutup teks pill identitas Asisten AI Nori.
        f'<span class="fnb-pill" style="background:{PALETTE["surface_alt"]};color:{PALETTE["text_muted"]};">'  # Membuka pill label nama model/policy aktif.
        f'{html.escape(policy_badge)}</span></div>'  # Menyisipkan label policy yang sudah di-escape dan menutup baris badge.
        f'<div style="font-size:15px;font-weight:700;color:{PALETTE["text"]};margin-top:6px;line-height:20px;">'  # Membuka blok judul saran utama asisten.
        f'{html.escape(headline)}</div>'  # Menyisipkan judul saran yang telah di-escape.
        f'<div style="font-size:13px;color:{PALETTE["text_muted"]};margin-top:2px;line-height:19px;">'  # Membuka blok teks deskripsi saran lanjutan.
        f'{html.escape(advice)}</div>'  # Menyisipkan isi saran yang telah di-escape.
        f'</div></div>'  # Menutup kolom teks dan kontainer kartu asisten Nori.
    )


def render_plus_nasi_pill() -> str:  # Mendefinisikan fungsi pembangun HTML badge penanda menu +Nasi Putih.
    """Render the '+Nasi Putih' badge with the exported FigCraft rice icon."""
    rice_img = render_icon_img("rice-tag", size=16, alt="")  # Merender ikon mangkuk nasi berukuran 16 piksel.
    return (  # Mengembalikan elemen pill HTML bertuliskan +Nasi Putih.
        f'<span class="fnb-pill" style="background:{PALETTE["primary_soft"]};'  # Membuka span pill dengan latar hijau lembut.
        f'color:{PALETTE["primary_text"]};border:1px solid {PALETTE["primary"]};">'  # Menetapkan warna teks hijau tua dan garis tepi hijau primer.
        f'{rice_img}<span>+Nasi Putih</span></span>'  # Menyisipkan ikon nasi beserta teks labelnya.
    )


def build_event_timeline_html(df_hist: pd.DataFrame, enable_events: bool) -> str:  # Mendefinisikan pembangun HTML strip riwayat event acak kiriman dan pengeluaran.
    """Build compact timeline pills for mid-month Kiriman and Pengeluaran Mendadak events."""
    if df_hist is None or df_hist.empty:  # Memeriksa apakah tabel riwayat masih kosong atau None.
        return ""  # Mengembalikan string kosong jika belum ada riwayat langkah.

    has_cols = {"day", "event_kiriman", "event_pengeluaran"}.issubset(set(df_hist.columns))  # Memverifikasi bahwa kolom hari dan event acak tersedia di DataFrame.
    if not has_cols:  # Memeriksa jika kolom yang dibutuhkan tidak lengkap.
        return ""  # Mengembalikan string kosong agar tidak memicu KeyError.

    pills: list[str] = []  # Menyiapkan daftar penampung elemen pill HTML untuk setiap event yang muncul.
    ok_bg, ok_fg = STATUS_TONES["success"]  # Mengambil pasangan warna sukses untuk badge kiriman uang.
    warn_bg, warn_fg = STATUS_TONES["warning"]  # Mengambil pasangan warna peringatan untuk badge pengeluaran mendadak.

    for row in df_hist.itertuples():  # Mengiterasi setiap baris riwayat langkah sebagai namedtuple.
        day_num = int(row.day)  # Mengambil nomor hari terjadinya langkah tersebut.
        kiriman = float(getattr(row, "event_kiriman", 0.0) or 0.0)  # Mengambil nominal event kiriman uang atau nol jika tidak ada.
        pengeluaran = float(getattr(row, "event_pengeluaran", 0.0) or 0.0)  # Mengambil nominal event pengeluaran mendadak atau nol jika tidak ada.
        if kiriman > 0:  # Memeriksa apakah terjadi event kiriman uang pada langkah ini.
            label = html.escape(f"+Kiriman H{day_num}: +{fmt_idr(kiriman)}", quote=True)  # Menyusun dan meng-escape teks label kiriman uang.
            pills.append(  # Menambahkan pill hijau kiriman uang ke daftar pills.
                f'<span class="fnb-event-pill" style="background:{ok_bg};color:{ok_fg};">{label}</span>'  # Membentuk span badge event kiriman uang.
            )
        if pengeluaran > 0:  # Memeriksa apakah terjadi event pengeluaran mendadak pada langkah ini.
            label = html.escape(f"-Pengeluaran H{day_num}: -{fmt_idr(pengeluaran)}", quote=True)  # Menyusun dan meng-escape teks label pengeluaran mendadak.
            pills.append(  # Menambahkan pill kuning pengeluaran mendadak ke daftar pills.
                f'<span class="fnb-event-pill" style="background:{warn_bg};color:{warn_fg};">{label}</span>'  # Membentuk span badge event pengeluaran mendadak.
            )

    if not pills:  # Memeriksa apakah belum ada satu pun event yang tercatat pada riwayat.
        if not enable_events:  # Memeriksa apakah fitur event acak memang sedang dimatikan.
            return ""  # Mengembalikan string kosong jika event acak nonaktif.
        return (  # Mengembalikan keterangan singkat ketika event aktif namun belum terpicu.
            f'<div class="fnb-event-strip" style="font-size:12px;color:{PALETTE["text_muted"]};">'  # Membuka strip keterangan status event aktif.
            f'<span>Event Acak Aktif: belum ada kiriman maupun pengeluaran mendadak tercatat.</span>'  # Menampilkan teks bahwa belum ada event acak yang terjadi.
            f'</div>'  # Menutup strip keterangan event.
        )

    return (  # Mengembalikan blok strip HTML berisi seluruh pill event yang telah terjadi.
        f'<div class="fnb-event-strip">'  # Membuka kontainer flex strip riwayat event.
        f'<span style="font-size:12px;font-weight:700;color:{PALETTE["text_muted"]};">Riwayat Event:</span>'  # Menampilkan label judul Riwayat Event.
        f'{"".join(pills)}</div>'  # Menggabungkan seluruh pill event lalu menutup kontainer strip.
    )


def build_agent_legend_html(  # Mendefinisikan pembangun HTML legenda 3 tier makan dan 3 sinyal keputusan agen RL.
    mean_prices: Optional[Mapping[int, float]] = None,  # Menerima pemetaan opsional rata-rata harga aktual per tier dari katalog.
    mean_deltas: Optional[Mapping[int, float]] = None,  # Menerima pemetaan opsional rata-rata perubahan gizi per tier.
) -> str:
    """Build a concise 3-tier & RL decision-signal legend without Markdown block indentation."""
    fallback_prices = {0: 8_500.0, 1: 19_917.0, 2: 33_500.0}  # Menetapkan nilai rata-rata harga cadangan per tier jika tidak dipasok dari environment.
    fallback_deltas = {0: -2.0, 1: 2.5, 2: 5.5}  # Menetapkan nilai rata-rata dGizi cadangan per tier.

    tier_cards_spec = [  # Mendefinisikan spesifikasi judul dan deskripsi ringkas untuk ketiga kartu tier.
        (0, "Tier 0: Mode Darurat", "Hemat biaya saat saldo menipis; pemakaian beruntun perlu diwaspadai."),  # Menentukan detail penjelasan untuk Tier 0 Mode Darurat.
        (1, "Tier 1: Mode Warteg", "Pilihan utama penyeimbang porsi harian antara biaya dan skor gizi."),  # Menentukan detail penjelasan untuk Tier 1 Mode Warteg.
        (2, "Tier 2: Mode Sehat / Sultan", "Meningkatkan atau memulihkan skor gizi cepat ketika pace anggaran surplus."),  # Menentukan detail penjelasan untuk Tier 2 Mode Sehat/Sultan.
    ]

    cards: list[str] = []  # Menyiapkan daftar penampung HTML untuk ketiga kartu tier.
    for tid, title, desc in tier_cards_spec:  # Mengiterasi spesifikasi tiap tier dari 0 sampai 2.
        style = TIER_STYLES[tid]  # Mengambil palet warna dan gaya visual untuk tier saat ini.
        icon_name = tier_icon_name(tid, skipped=False)  # Mengambil nama ikon SVG yang sesuai dengan tier saat ini.
        icon_html = render_icon_img(icon_name, size=24, alt="") if icon_name else ""  # Merender tag <img> ikon tier berukuran 24 piksel.
        price_val = float((mean_prices or {}).get(tid, fallback_prices[tid]))  # Mengambil rata-rata harga dari parameter atau nilai cadangan.
        delta_val = float((mean_deltas or {}).get(tid, fallback_deltas[tid]))  # Mengambil rata-rata dGizi dari parameter atau nilai cadangan.
        cards.append(  # Menambahkan markup kartu tier lengkap ke daftar cards.
            f'<div class="fnb-legend-card">'  # Membuka kontainer kartu legenda tier.
            f'<div style="display:flex;align-items:center;gap:8px;">{icon_html}'  # Menyusun baris ikon dan pill nama tier.
            f'<span class="fnb-pill" style="background:{style["bg"]};color:{style["text"]};">'  # Membuka pill berwarna sesuai gaya tier.
            f'{html.escape(title)}</span></div>'  # Menyisipkan judul tier yang sudah di-escape dan menutup baris atas kartu.
            f'<div class="tabular-nums" style="font-size:13px;font-weight:700;color:{PALETTE["text"]};margin-top:8px;">'  # Membuka baris angka rata-rata harga dan dGizi.
            f'Rata-rata {fmt_idr(price_val)} &bull; dGizi {delta_val:+.1f}</div>'  # Menampilkan ringkasan harga dan perubahan skor gizi rata-rata.
            f'<div style="font-size:12px;color:{PALETTE["text_muted"]};margin-top:4px;line-height:18px;">'  # Membuka blok teks deskripsi fungsi tier.
            f'{html.escape(desc)}</div></div>'  # Menyisipkan deskripsi fungsi tier lalu menutup kartu.
        )

    signals = (  # Menyusun kotak penjelasan tiga sinyal utama yang memengaruhi keputusan agen RL.
        f'<div style="margin-top:12px;padding:12px 14px;border-radius:12px;background:{PALETTE["surface_alt"]};'  # Membuka kontainer kotak sinyal keputusan agen RL.
        f'font-size:13px;line-height:20px;color:{PALETTE["text"]};">'  # Mengatur tipografi kotak penjelasan sinyal keputusan.
        f'<strong>3 Sinyal Keputusan Agen RL:</strong><br>'  # Menampilkan subjudul 3 Sinyal Keputusan Agen RL.
        f'&bull; <strong>Budget Pacing Ratio (<code>obs[4]</code>):</strong> membandingkan sisa saldo per sisa waktu makan terhadap rata-rata harga Warteg.<br>'  # Menjelaskan peran rasio pace anggaran terhadap keputusan agen.
        f'&bull; <strong>Skor Gizi vs Batas Aman (50):</strong> saat skor mendekati atau di bawah batas aman, agen memprioritaskan pemulihan gizi.<br>'  # Menjelaskan prioritas pemulihan gizi saat mendekati batas aman 50.
        f'&bull; <strong>Action Masking (<code>MaskablePPO</code>):</strong> menutup tier yang melebihi sisa saldo agar agen tidak memilih aksi mustahil.'  # Menjelaskan mekanisme masking aksi pada MaskablePPO.
        f'</div>'  # Menutup kontainer kotak sinyal keputusan.
    )
    return f'<div class="fnb-legend-grid">{"".join(cards)}</div>{signals}'  # Menggabungkan grid tiga kartu tier dan kotak sinyal lalu mengembalikannya.
