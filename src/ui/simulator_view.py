"""
Interactive Live Simulator view (Tab 1) implementing MVP and supporting components
in the fused Fresh Nutri-Bento (Yazio-inspired) style.
"""  # Mendokumentasikan modul tampilan Tab 1 Live Simulator dalam gaya visual Fresh Nutri-Bento.
from __future__ import annotations  # Mengaktifkan penundaan evaluasi anotasi tipe Python.

import html  # Mengimpor modul html untuk melakukan escaping teks dinamis sebelum disisipkan ke HTML.
from typing import Optional  # Mengimpor tipe Optional untuk parameter yang dapat bernilai None.

import pandas as pd  # Mengimpor pandas untuk mengolah DataFrame riwayat langkah dan log harian.
import plotly.graph_objects as go  # Mengimpor Plotly Graph Objects untuk membuat ring skor gizi dan grafik tren.
from plotly.subplots import make_subplots  # Mengimpor make_subplots untuk grafik tren dua sumbu Y (saldo dan skor gizi).
import streamlit as st  # Mengimpor Streamlit untuk merender tata letak, tombol kontrol, metrik, dan grafik.

try:  # Memulai blok impor dari namespace src.backend dan src.ui saat dijalankan dari root.
    from src.backend import (  # Mengimpor konstanta, state, dan fungsi eksekusi simulasi dari backend.
        POLICY_LABELS,  # Mengimpor pemetaan kode policy ke label tampilan.
        SimulationState,  # Mengimpor dataclass state simulasi aktif.
        build_end_summary,  # Mengimpor fungsi penyusun ringkasan akhir bulan dan rekomendasi.
        create_simulation,  # Mengimpor fungsi pembuat ulang episode simulasi baru.
        get_today_slots,  # Mengimpor fungsi pengambil daftar slot makan hari berjalan.
        history_dataframe,  # Mengimpor fungsi konversi riwayat langkah menjadi DataFrame.
        run_full_month,  # Mengimpor fungsi penjalan simulasi penuh hingga akhir bulan.
        step_day,  # Mengimpor fungsi penjalan simulasi untuk menyelesaikan sisa hari ini.
        step_once,  # Mengimpor fungsi pemaju simulasi sebanyak satu slot makan.
    )
    from src.ui.components import (  # Mengimpor builder HTML komponen dan loader ikon SVG dari components.
        build_agent_legend_html,  # Mengimpor pembangun HTML panduan 3 tier dan sinyal agen RL.
        build_event_timeline_html,  # Mengimpor pembangun HTML strip riwayat event acak.
        build_nori_assistant_card_html,  # Mengimpor pembangun HTML kartu asisten AI Nori.
        render_icon_img,  # Mengimpor perender tag <img> ikon SVG aman.
        render_plus_nasi_pill,  # Mengimpor perender badge +Nasi Putih.
        slot_icon_name,  # Mengimpor pemeta label waktu makan ke nama ikon SVG.
        tier_icon_name,  # Mengimpor pemeta tier makan atau puasa ke nama ikon SVG.
    )
    from src.ui.sidebar import STATE_KEY  # Mengimpor kunci session_state tempat SimulationState disimpan.
    from src.ui.styles import MACROS, PALETTE, STATUS_TONES, TIER_STYLES, fmt_idr  # Mengimpor token warna, gaya tier, dan pemformat Rupiah.
except ImportError:  # Menangani impor relatif ketika aplikasi dijalankan dari dalam direktori src.
    from backend import (  # Mengimpor simbol backend melalui namespace backend.
        POLICY_LABELS,  # Mengimpor pemetaan kode policy ke label tampilan.
        SimulationState,  # Mengimpor dataclass state simulasi.
        build_end_summary,  # Mengimpor penyusun ringkasan akhir bulan.
        create_simulation,  # Mengimpor pembuat episode simulasi baru.
        get_today_slots,  # Mengimpor pengambil slot makan hari ini.
        history_dataframe,  # Mengimpor pengonversi riwayat menjadi DataFrame.
        run_full_month,  # Mengimpor penjalan simulasi penuh 1 bulan.
        step_day,  # Mengimpor penjalan simulasi 1 hari.
        step_once,  # Mengimpor pemaju simulasi 1 langkah makan.
    )
    from ui.components import (  # Mengimpor helper komponen melalui namespace ui.
        build_agent_legend_html,  # Mengimpor pembangun legenda agen RL.
        build_event_timeline_html,  # Mengimpor pembangun strip timeline event.
        build_nori_assistant_card_html,  # Mengimpor pembangun kartu asisten Nori.
        render_icon_img,  # Mengimpor perender ikon SVG.
        render_plus_nasi_pill,  # Mengimpor perender badge +Nasi Putih.
        slot_icon_name,  # Mengimpor pemeta ikon slot waktu makan.
        tier_icon_name,  # Mengimpor pemeta ikon tier.
    )
    from ui.sidebar import STATE_KEY  # Mengimpor kunci session_state dari sidebar.
    from ui.styles import MACROS, PALETTE, STATUS_TONES, TIER_STYLES, fmt_idr  # Mengimpor token gaya melalui namespace ui.


def _tier_badge_style(tier_used: Optional[int], skipped: bool, pending: bool = False) -> dict:  # Mendefinisikan helper penentu gaya badge kartu slot makan.
    if pending:  # Memeriksa apakah slot makan belum dijalankan.
        return {"label": "Menunggu", "color": PALETTE["text_muted"], "text": PALETTE["text_muted"], "bg": PALETTE["surface_alt"]}  # Mengembalikan gaya abu-abu netral dengan label Menunggu.
    if skipped:  # Memeriksa apakah slot makan dilewati sebagai puasa.
        return TIER_STYLES["skip"]  # Mengembalikan gaya merah status Puasa dari TIER_STYLES.
    if tier_used in TIER_STYLES:  # Memeriksa apakah kode tier terpakai terdaftar di TIER_STYLES.
        return TIER_STYLES[int(tier_used)]  # Mengembalikan gaya visual sesuai kode tier terpakai.
    return {"label": "Lainnya", "color": PALETTE["text_muted"], "text": PALETTE["text_muted"], "bg": PALETTE["surface_alt"]}  # Mengembalikan gaya cadangan netral jika kode tier di luar daftar.


def _gizi_status_meta(gizi: float, target: float, gizi_aman: float) -> tuple[str, str, str]:  # Mendefinisikan helper penentu label status, warna ring, dan latar badge skor gizi.
    """Return (label, ring_color, soft_bg) following non-punitive color rules."""
    if gizi <= 0.0:  # Memeriksa apakah skor gizi sudah habis hingga nol.
        return "Perlu Perhatian (Sakit)", PALETTE["error"], PALETTE["error_soft"]  # Mengembalikan status kritis merah saat skor gizi habis.
    if gizi < gizi_aman:  # Memeriksa apakah skor gizi berada di bawah batas aman (50).
        return "Waspada Gizi", PALETTE["warning"], PALETTE["warning_soft"]  # Mengembalikan status peringatan amber saat di bawah batas aman.
    if gizi < target:  # Memeriksa apakah skor gizi di atas batas aman namun belum mencapai target.
        return "Cukup (Di Bawah Target)", PALETTE["warning"], PALETTE["warning_soft"]  # Mengembalikan status cukup berwarna amber lembut.
    return "Aman & Sesuai Target", PALETTE["primary"], PALETTE["primary_soft"]  # Mengembalikan status hijau aman saat skor gizi memenuhi target.


def _nutrition_ring_figure(gizi: float, target: float, gizi_aman: float) -> go.Figure:  # Mendefinisikan pembangun grafik cincin melingkar untuk menampilkan skor gizi.
    """Create a Yazio-inspired circular progress ring for Skor Gizi."""
    clamped = max(0.0, min(100.0, float(gizi)))  # Membatasi nilai skor gizi agar tetap berada dalam rentang 0 sampai 100.
    _, ring_color, _ = _gizi_status_meta(clamped, target, gizi_aman)  # Mengambil warna cincin yang sesuai dengan status skor gizi.

    fig = go.Figure(  # Membuat objek Figure Plotly dengan satu diagram donat tipis.
        data=[  # Mengisi daftar trace dengan diagram Pie berlubang besar.
            go.Pie(  # Membuat cincin progres skor gizi dari 0 sampai 100.
                values=[clamped, max(100.0 - clamped, 0.001)],  # Membagi nilai terisi dan sisa ruang cincin agar tidak nol seluruhnya.
                hole=0.76,  # Mengatur lubang tengah sebesar 76% sehingga membentuk cincin tipis.
                sort=False,  # Mempertahankan urutan segmen terisi lalu sisa track.
                direction="clockwise",  # Menggambar progres searah jarum jam.
                rotation=0,  # Memulai sudut cincin dari posisi jam 12.
                textinfo="none",  # Menyembunyikan label teks bawaan pada segmen cincin.
                hoverinfo="skip",  # Menonaktifkan tooltip hover karena angka ditampilkan di tengah cincin.
                marker=dict(  # Mengatur warna segmen aktif dan segmen track latar belakang.
                    colors=[ring_color, PALETTE["surface_alt"]],  # Memakai warna semantik gizi untuk segmen aktif dan abu-abu lembut untuk sisa track.
                    line=dict(color=PALETTE["surface"], width=0),  # Menghilangkan garis tepi antar segmen cincin.
                ),
            )
        ]
    )
    fig.update_layout(  # Mengatur tata letak, tinggi, latar transparan, dan anotasi angka tengah cincin.
        showlegend=False,  # Menyembunyikan legenda karena arti cincin sudah jelas.
        margin=dict(l=4, r=4, t=4, b=4),  # Memperkecil margin di sekeliling cincin agar pas di dalam kartu.
        height=168,  # Menetapkan tinggi grafik cincin sebesar 168 piksel.
        paper_bgcolor="rgba(0,0,0,0)",  # Membuat latar belakang luar grafik transparan.
        plot_bgcolor="rgba(0,0,0,0)",  # Membuat latar belakang plot transparan.
        annotations=[  # Menambahkan anotasi teks nilai skor gizi di titik pusat cincin.
            dict(  # Mendefinisikan anotasi skor gizi dan label '/ 100 gizi' di tengah.
                text=(  # Menyusun markup teks angka besar dan sublabel skor gizi.
                    f"<span style='font-size:28px;font-weight:800;color:{PALETTE['text']};'>"  # Memformat angka skor gizi berukuran besar dan tebal.
                    f"{clamped:.0f}</span><br>"  # Menampilkan nilai skor gizi bulat diikuti ganti baris.
                    f"<span style='font-size:12px;color:{PALETTE['text_muted']};'>/ 100 gizi</span>"  # Menampilkan sublabel skala maksimal 100 gizi.
                ),
                x=0.5,  # Memposisikan anotasi tepat di tengah horizontal kanvas.
                y=0.5,  # Memposisikan anotasi tepat di tengah vertikal kanvas.
                showarrow=False,  # Menonaktifkan panah penunjuk pada anotasi.
            )
        ],
    )
    return fig  # Mengembalikan objek Figure cincin skor gizi yang siap dirender.


def _macro_bars_html(slots: list[dict]) -> str:  # Mendefinisikan pembangun HTML bilah proporsi makronutrisi untuk hari tampilan aktif.
    """Build thin Yazio-inspired macro bars from the active day's logged meals."""
    carbs = sum(float(s.get("carbohydrate") or 0.0) for s in slots if not s.get("pending"))  # Menjumlahkan asupan gram karbohidrat dari seluruh slot yang sudah selesai hari ini.
    protein = sum(float(s.get("proteins") or 0.0) for s in slots if not s.get("pending"))  # Menjumlahkan asupan gram protein dari slot yang sudah selesai hari ini.
    fat = sum(float(s.get("fat") or 0.0) for s in slots if not s.get("pending"))  # Menjumlahkan asupan gram lemak dari slot yang sudah selesai hari ini.
    total_g = max(carbs + protein + fat, 1.0)  # Menghitung total gram ketiga makro dengan batas bawah 1.0 agar aman dari pembagian nol.

    bars = [  # Menyiapkan daftar tuple label, total gram, dan warna untuk tiga bilah makro.
        ("Karbohidrat", carbs, MACROS["carbs"]),  # Spesifikasi bilah untuk Karbohidrat.
        ("Protein", protein, MACROS["protein"]),  # Spesifikasi bilah untuk Protein.
        ("Lemak", fat, MACROS["fat"]),  # Spesifikasi bilah untuk Lemak.
    ]
    rows_html = []  # Menyiapkan daftar potongan HTML untuk setiap baris bilah makronutrisi.
    for label, val, color in bars:  # Mengiterasi ketiga jenis makronutrisi.
        pct = min(100.0, (val / total_g) * 100.0) if (carbs + protein + fat) > 0 else 0.0  # Menghitung persentase lebar bilah masing-masing makronutrisi.
        rows_html.append(  # Menambahkan markup HTML satu baris bilah makro ke daftar rows_html.
            f"<div style='margin-top:8px;'>"  # Membuka pembungkus satu baris bilah makro.
            f"  <div style='display:flex;justify-content:space-between;font-size:12px;font-weight:600;color:{PALETTE['text']};'>"  # Membuka baris header nama makro dan nilai gramnya.
            f"    <span>{label}</span>"  # Menampilkan nama makronutrisi.
            f"    <span class='tabular-nums' style='color:{PALETTE['text_muted']};'>{val:.1f} g</span>"  # Menampilkan jumlah gram makronutrisi satu desimal.
            f"  </div>"  # Menutup baris header nama dan nilai makronutrisi.
            f"  <div style='height:6px;width:100%;background:{PALETTE['surface_alt']};border-radius:9999px;margin-top:4px;overflow:hidden;'>"  # Membuka track latar belakang bilah makro.
            f"    <div style='height:100%;width:{pct:.1f}%;background:{color};border-radius:9999px;'></div>"  # Mengisi bilah progres berwarna sesuai persentase makronutrisi.
            f"  </div>"  # Menutup track bilah makro.
            f"</div>"  # Menutup pembungkus baris bilah makro.
        )
    return "".join(rows_html)  # Menggabungkan ketiga baris bilah makronutrisi menjadi satu string HTML.


def _render_nori_assistant(state: SimulationState) -> None:  # Mendefinisikan fungsi perender banner asisten AI Nori yang adaptif terhadap kondisi simulasi.
    """Render context-aware floating AI Assistant Nori banner inside Live Simulator."""
    cfg = state.config  # Mengambil konfigurasi simulasi aktif.
    env = state.env  # Mengambil instance environment simulasi aktif.
    meals_left = max(env.total_steps - env.t, 1)  # Menghitung sisa waktu makan minimal 1 langkah untuk perhitungan pace.
    pace_raw = (env.saldo / meals_left) / max(float(env.ref_price), 1.0)  # Menghitung rasio budget pacing saat ini terhadap harga rata-rata Warteg.
    policy_label = state.resolved_model_label or POLICY_LABELS.get(cfg.policy_type, cfg.policy_type)  # Menentukan label model atau strategi yang tampil pada badge asisten.
    last = state.history[-1] if state.history else None  # Mengambil catatan langkah terakhir jika simulasi sudah berjalan.

    if not state.history:  # Memeriksa apakah simulasi baru dibuat dan belum melangkah.
        headline = "Siap membantu merancang strategi makan 30 hari."  # Menetapkan judul sambutan awal asisten Nori.
        advice = (  # Menyusun saran awal berisi informasi modal awal dan pace awal.
            f"Saldo awal {fmt_idr(env.budget_awal)} memberi pace awal {pace_raw:.2f}x rata-rata Warteg. "
            "Klik Simulasikan 1 Bulan atau jalankan bertahap."
        )
    elif state.done:  # Memeriksa apakah episode simulasi telah berakhir.
        summary = build_end_summary(state)  # Mengambil ringkasan akhir bulan untuk status dan rekomendasinya.
        headline = summary["status_label"]  # Menampilkan status kelulusan akhir sebagai judul kartu Nori.
        advice = summary["recommendation"]  # Menampilkan teks rekomendasi akhir sebagai isi saran kartu Nori.
    elif env.gizi < cfg.gizi_aman or (last and int(last.get("streak_darurat", 0)) >= 3):  # Memeriksa kondisi rawan gizi di bawah batas aman atau streak darurat panjang.
        headline = "Saatnya jaga keseimbangan skor gizi harian."  # Menetapkan judul peringatan menjaga skor gizi.
        advice = (  # Menyusun saran pemulihan gizi dengan Mode Warteg atau Mode Sehat.
            f"Skor gizi kini {env.gizi:.0f}/100. Sisipkan Mode Warteg atau Mode Sehat jika saldo mencukupi "
            "untuk menghindari penalti kesehatan."
        )
    elif pace_raw < 0.7:  # Memeriksa kondisi ketika rasio pace anggaran mulai mengetat di bawah 0.7x.
        headline = "Anggaran mengetat, prioritaskan opsi hemat terukur."  # Menetapkan judul saran penghematan terukur.
        advice = (  # Menyusun saran kombinasi Mode Darurat dan Warteg saat anggaran ketat.
            f"Pace anggaran berada di {pace_raw:.2f}x rata-rata Warteg. Padukan Mode Darurat dengan "
            "Warteg saat ada kelonggaran saldo."
        )
    elif env.gizi >= cfg.target_gizi_min and pace_raw >= 1.0:  # Memeriksa kondisi optimal ketika gizi mencapai target dan pace cukup leluasa.
        headline = "Pace anggaran dan skor gizi berada pada jalur aman."  # Menetapkan judul kondisi stabil dan aman.
        advice = (  # Menyusun saran menjaga variasi Mode Warteg dan Mode Sehat.
            f"Pace {pace_raw:.2f}x cukup leluasa dengan skor gizi {env.gizi:.0f}/100. "
            "Agen bisa menjaga variasi Mode Warteg dan Mode Sehat."
        )
    else:  # Menangani kondisi menengah ketika simulasi berjalan seimbang.
        headline = "Simulasi berjalan stabil antara hemat biaya dan gizi."  # Menetapkan judul kondisi simulasi seimbang.
        advice = (  # Menyusun ringkasan angka pace saat ini dan skor gizi terhadap target.
            f"Pace saat ini {pace_raw:.2f}x rata-rata Warteg dengan skor gizi {env.gizi:.0f}/100 "
            f"(target {cfg.target_gizi_min:.0f}/100)."
        )

    st.markdown(  # Merender kartu asisten AI Nori ke halaman Streamlit.
        build_nori_assistant_card_html(headline=headline, advice=advice, policy_badge=policy_label),  # Membangun HTML kartu Nori dari headline, saran, dan badge policy.
        unsafe_allow_html=True,  # Mengizinkan rendering HTML kartu asisten Nori.
    )


def _render_hero_section(state: SimulationState) -> None:  # Mendefinisikan fungsi perender bagian hero saldo dan kartu ring skor gizi.
    cfg = state.config  # Mengambil konfigurasi simulasi aktif.
    env = state.env  # Mengambil instance environment simulasi aktif.
    slots = get_today_slots(state)  # Mengambil daftar slot makan untuk hari yang sedang ditampilkan.
    day_display = slots[0]["day"] if slots else 1  # Menentukan nomor hari tampilan dari daftar slot hari ini.
    meals_left = max(env.total_steps - env.t, 1)  # Menghitung sisa langkah makan minimal 1 untuk menghindari pembagian nol.
    allowance_per_meal = env.saldo / meals_left  # Menghitung rata-rata jatah biaya per waktu makan dari sisa saldo.
    ref_price = max(float(env.ref_price), 1.0)  # Mengambil harga referensi rata-rata Mode Warteg dengan batas bawah 1.0.
    pace_raw = allowance_per_meal / ref_price  # Menghitung rasio budget pacing terhadap harga referensi Warteg.
    pace_pct = min(max(pace_raw / 1.5, 0.0), 1.0) * 100.0  # Mengubah rasio pace ke persentase lebar bilah meter pada skala 0 sampai 1.5x.
    policy_label = state.resolved_model_label or POLICY_LABELS.get(cfg.policy_type, cfg.policy_type)  # Menentukan label agen/model aktif untuk badge di kartu hero.

    if pace_raw >= 1.0:  # Menentukan zona pacing saat anggaran per makan >= 1.0x harga Warteg.
        zone_label = "Leluasa"  # Menetapkan label zona pacing Leluasa.
        zone_color = "#34D06B"  # Menetapkan warna hijau cerah untuk bilah meter zona Leluasa.
    elif pace_raw >= 0.7:  # Menentukan zona pacing saat anggaran berada di antara 0.7x hingga 1.0x harga Warteg.
        zone_label = "Seimbang"  # Menetapkan label zona pacing Seimbang.
        zone_color = PALETTE["primary"]  # Menetapkan warna hijau primer untuk bilah meter zona Seimbang.
    else:  # Menentukan zona pacing saat anggaran mengetat di bawah 0.7x harga Warteg.
        zone_label = "Hemat"  # Menetapkan label zona pacing Hemat.
        zone_color = PALETTE["warning"]  # Menetapkan warna amber untuk bilah meter zona Hemat.

    if not state.history:  # Menyusun teks catatan pace saat simulasi belum mulai melangkah.
        pace_note = "Siap memulai simulasi 30 hari. Klik Simulasikan 1 Bulan atau jalankan bertahap."  # Memberi instruksi singkat untuk memulai simulasi.
    elif pace_raw >= 1.0:  # Menyusun catatan pace ketika anggaran leluasa.
        pace_note = f"Anggaran harian cukup leluasa (pace {pace_raw:.2f}x rata-rata Warteg)."  # Menginformasikan anggaran masih cukup leluasa.
    elif pace_raw >= 0.7:  # Menyusun catatan pace ketika anggaran dalam kondisi seimbang.
        pace_note = f"Anggaran terkendali (pace {pace_raw:.2f}x rata-rata Warteg), ideal memadukan Warteg dan Darurat."  # Menginformasikan strategi kombinasi Warteg dan Darurat.
    else:  # Menyusun catatan pace ketika anggaran mengetat.
        pace_note = f"Anggaran mengetat (pace {pace_raw:.2f}x rata-rata Warteg), sistem mengutamakan pilihan hemat."  # Menginformasikan prioritas pilihan hemat karena anggaran mengetat.

    col_hero, col_ring = st.columns([2.15, 1.0], gap="medium")  # Membagi bagian atas tab menjadi kolom hero lebar dan kolom ring skor gizi.

    with col_hero:  # Membuka kolom kiri untuk merender kartu hero hijau tua sisa saldo dan pacing meter.
        slot_keys = ("slot-pagi", "slot-siang", "slot-malam") if cfg.meals_per_day == 3 else ("slot-pagi", "slot-malam")  # Memilih daftar ikon slot sesuai pola makan 3x atau 2x sehari.
        hero_slots_icons = "".join(render_icon_img(k, size=16, alt="") for k in slot_keys)  # Merender ikon waktu makan berukuran 16 piksel menjadi satu deret HTML.
        pace_meter_html = (  # Menyusun blok HTML kotak Budget Pacing Meter di dalam kartu hero.
            f'<div class="fnb-pace-box">'  # Membuka kotak transparan Budget Pacing Meter.
            f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;font-size:12px;">'  # Membuka baris judul dan nilai rasio pacing.
            f'<span>Budget Pacing Meter &bull; <strong>{zone_label}</strong></span>'  # Menampilkan label zona pacing saat ini.
            f'<span class="tabular-nums"><strong>{pace_raw:.2f}x</strong> ({fmt_idr(allowance_per_meal)}/makan vs {fmt_idr(ref_price)})</span>'  # Menampilkan angka rasio pace serta perbandingan jatah per makan terhadap harga Warteg.
            f'</div>'  # Menutup baris judul dan angka pacing.
            f'<div class="fnb-pace-track">'  # Membuka jalur track bilah progres pacing.
            f'<div class="fnb-pace-fill" style="width:{pace_pct:.1f}%;background:{zone_color};"></div>'  # Menggambar isi bilah progres sesuai persentase dan warna zona.
            f'<div class="fnb-pace-ref" title="Patokan 1.0x harga Warteg"></div>'  # Menggambar garis penanda patokan 1.0x harga Warteg pada posisi 66.7%.
            f'</div>'  # Menutup jalur track bilah pacing.
            f'<div style="display:flex;justify-content:space-between;font-size:11px;color:rgba(255,255,255,0.8);margin-top:4px;">'  # Membuka baris skala keterangan di bawah bilah pacing.
            f'<span>0.0x Ketat</span><span>1.0x Warteg</span><span>1.5x+ Leluasa</span>'  # Menampilkan tiga titik skala keterangan pacing.
            f'</div></div>'  # Menutup baris skala dan kotak Budget Pacing Meter.
        )
        st.markdown(  # Merender keseluruhan kartu hero saldo, status hari, dan Budget Pacing Meter.
            f'<div class="fnb-hero">'  # Membuka kontainer kartu hero berwarna hijau hutan.
            f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">'  # Membuka baris atas berisi pill policy aktif dan pill pola makan.
            f'<span class="fnb-pill" style="background:rgba(255,255,255,0.16);color:#FFFFFF;">{html.escape(policy_label)}</span>'  # Menampilkan badge nama model atau strategi aktif.
            f'<span class="fnb-pill" style="background:rgba(255,255,255,0.94);color:{PALETTE["text"]};">{hero_slots_icons}'  # Membuka badge putih berisi ikon slot dan teks pola makan.
            f'<span>Pola {cfg.meals_per_day}x/hari ({env.total_steps} langkah)</span></span>'  # Menampilkan teks pola frekuensi makan harian dan total langkahnya.
            f'</div>'  # Menutup baris badge atas kartu hero.
            f'<div style="margin-top:16px;font-size:14px;color:rgba(255,255,255,0.84);font-weight:500;">'  # Membuka subjudul informasi hari dan label Sisa Saldo.
            f'Hari ke-{day_display} dari {cfg.n_days} &bull; Sisa Saldo</div>'  # Menampilkan hari tampilan saat ini dari total hari simulasi.
            f'<div class="tabular-nums" style="font-size:38px;font-weight:800;line-height:46px;letter-spacing:-0.01em;margin-top:4px;">'  # Membuka elemen angka besar sisa saldo uang.
            f'{fmt_idr(env.saldo)}</div>'  # Menampilkan nominal sisa saldo dalam format Rupiah.
            f'<div style="margin-top:10px;font-size:14px;color:rgba(255,255,255,0.9);line-height:20px;max-width:65ch;">'  # Membuka blok teks catatan kondisi pacing anggaran.
            f'{html.escape(pace_note)}</div>'  # Menyisipkan teks catatan pace anggaran yang sudah di-escape.
            f'{pace_meter_html}'  # Menyisipkan kotak Budget Pacing Meter yang sudah disusun.
            f'<div style="margin-top:12px;display:flex;gap:12px;flex-wrap:wrap;font-size:12px;color:rgba(255,255,255,0.86);">'  # Membuka baris metadata ringkas di kaki kartu hero.
            f'<span class="tabular-nums">Modal awal: {fmt_idr(env.budget_awal)}</span><span>&bull;</span>'  # Menampilkan nominal modal awal bulan.
            f'<span class="tabular-nums">Target kesehatan: {cfg.target_gizi_min:.0f}/100</span><span>&bull;</span>'  # Menampilkan target skor kesehatan akhir bulan.
            f'<span class="tabular-nums">Progres: {env.t}/{env.total_steps} makan</span>'  # Menampilkan progres jumlah langkah makan yang telah selesai.
            f'</div></div>',  # Menutup baris metadata kaki dan kartu hero.
            unsafe_allow_html=True,  # Mengizinkan rendering HTML kartu hero di Streamlit.
        )

    with col_ring:  # Membuka kolom kanan untuk merender kartu cincin skor gizi dan asupan makronutrisi hari ini.
        status_text, _, status_bg = _gizi_status_meta(env.gizi, cfg.target_gizi_min, cfg.gizi_aman)  # Mengambil label status gizi dan warna latar badge-nya.
        if status_bg == PALETTE["primary_soft"]:  # Menentukan warna teks badge ketika latar berwarna hijau lembut.
            badge_text_color = PALETTE["primary_text"]  # Memakai warna teks hijau tua.
        elif status_bg == PALETTE["error_soft"]:  # Menentukan warna teks badge ketika latar berwarna merah lembut.
            badge_text_color = STATUS_TONES["error"][1]  # Memakai warna teks merah tua dari STATUS_TONES.
        else:  # Menentukan warna teks badge ketika latar berwarna amber lembut.
            badge_text_color = STATUS_TONES["warning"][1]  # Memakai warna teks cokelat-amber dari STATUS_TONES.

        with st.container(border=True):  # Membuka container Streamlit bergaya kartu putih untuk cincin skor gizi.
            if env.gizi <= 0.0:  # Memilih ikon SVG untuk kondisi skor gizi habis.
                gizi_icon_key = "tier-puasa"  # Memakai ikon tier-puasa untuk status gizi habis.
            elif env.gizi < cfg.gizi_aman:  # Memilih ikon SVG untuk kondisi gizi di bawah batas aman.
                gizi_icon_key = "tier-darurat"  # Memakai ikon tier-darurat untuk status waspada gizi.
            elif env.gizi < cfg.target_gizi_min:  # Memilih ikon SVG untuk kondisi gizi di antara batas aman dan target.
                gizi_icon_key = "tier-warteg"  # Memakai ikon tier-warteg untuk status gizi cukup.
            else:  # Memilih ikon SVG untuk kondisi gizi memenuhi target.
                gizi_icon_key = "tier-sultan"  # Memakai ikon tier-sultan untuk status gizi aman sesuai target.
            gizi_icon_html = render_icon_img(gizi_icon_key, size=22, alt="")  # Merender ikon status skor gizi berukuran 22 piksel.
            st.markdown(  # Merender baris header kartu Skor Gizi beserta badge statusnya.
                f"<div style='display:flex;justify-content:space-between;align-items:center;gap:6px;'>"  # Membuka baris header flex untuk judul dan badge status gizi.
                f"  <span style='display:inline-flex;align-items:center;gap:8px;font-size:14px;font-weight:700;color:{PALETTE['text']};'>{gizi_icon_html}<span>Skor Gizi</span></span>"  # Menampilkan ikon status dan teks Skor Gizi.
                f"  <span class='fnb-pill' style='background:{status_bg};color:{badge_text_color};'>{html.escape(status_text)}</span>"  # Menampilkan badge status gizi sesuai ambang target.
                f"</div>",  # Menutup baris header kartu Skor Gizi.
                unsafe_allow_html=True,  # Mengizinkan rendering HTML header kartu Skor Gizi.
            )
            st.plotly_chart(  # Merender diagram cincin progres skor gizi Plotly.
                _nutrition_ring_figure(env.gizi, cfg.target_gizi_min, cfg.gizi_aman),  # Membangun grafik cincin dari skor gizi saat ini.
                width="stretch",  # Menyesuaikan lebar grafik dengan lebar kartu.
                config={"displayModeBar": False},  # Menyembunyikan toolbar Plotly agar tampilan cincin tetap bersih.
            )
            st.markdown(  # Merender subjudul dan bilah makronutrisi untuk hari yang sedang ditampilkan.
                f"<div style='font-size:12px;font-weight:600;color:{PALETTE['text_muted']};margin-top:-6px;'>"  # Membuka label keterangan asupan makro hari ini.
                f"Asupan makro hari ke-{day_display}"  # Menampilkan nomor hari asupan makro yang diringkas.
                f"</div>"  # Menutup label keterangan asupan makro.
                + _macro_bars_html(slots),  # Menggabungkan HTML tiga bilah makronutrisi hari berjalan.
                unsafe_allow_html=True,  # Mengizinkan rendering HTML bilah makronutrisi.
            )


def _render_notices(state: SimulationState) -> None:  # Mendefinisikan fungsi perender pesan notifikasi fallback, kompatibilitas, dan event langkah terakhir.
    notices: list[tuple[str, str, str]] = []  # Menyiapkan daftar tuple notifikasi berisi (judul, pesan, nada warna).
    if state.fallback_notice:  # Memeriksa apakah terdapat pemberitahuan pengalihan model fallback.
        notices.append(("Info", state.fallback_notice, "info"))  # Menambahkan notifikasi info mengenai fallback model.
    if state.model_compatibility_note:  # Memeriksa apakah terdapat catatan penyesuaian pola makan 2x sehari.
        notices.append(("Catatan Pola 2x", state.model_compatibility_note, "info"))  # Menambahkan notifikasi catatan kompatibilitas pola makan 2x.
    if (  # Memeriksa apakah model RL aktif dilatih pada kondisi event yang berbeda dengan simulasi berjalan.
        cfg_policy := state.config.policy_type
    ) in ("ppo", "mc") and state.trained_events is not None and state.trained_events != state.config.enable_events:
        trained_txt = "Events On" if state.trained_events else "Events Off"  # Menyusun label kondisi event saat model dilatih.
        active_txt = "Event Acak Aktif" if state.config.enable_events else "Event Acak Nonaktif"  # Menyusun label kondisi event pada simulasi saat ini.
        notices.append(  # Menambahkan notifikasi perbedaan konteks pelatihan model vs simulasi aktif.
            (
                "Konteks Pelatihan Model",  # Menetapkan judul notifikasi konteks model.
                f"Model terpilih ({state.resolved_experiment}) dilatih pada kondisi {trained_txt}, sedangkan simulasi berjalan memakai {active_txt}.",  # Menjelaskan perbedaan kondisi event antara pelatihan dan simulasi.
                "info",  # Menetapkan nada notifikasi sebagai info.
            )
        )

    if state.history:  # Memeriksa apakah sudah ada langkah makan terakhir untuk diperiksa status khususnya.
        last = state.history[-1]  # Mengambil catatan langkah simulasi paling akhir.
        if last.get("skipped"):  # Memeriksa apakah langkah terakhir dilewati sebagai puasa karena saldo tidak cukup.
            notices.append(  # Menambahkan notifikasi error saat slot makan terpaksa puasa.
                (
                    "Saldo Tidak Cukup",  # Menetapkan judul notifikasi saldo tidak cukup.
                    f"Pada Hari {last['day']} ({last['slot_label']}), saldo belum mencukupi menu termurah sehingga waktu makan ini dilewati (dGizi {last['health_delta']:+.0f}).",  # Menjelaskan hari, waktu, dan dampak dGizi akibat puasa.
                    "error",  # Menetapkan nada notifikasi sebagai error.
                )
            )
        elif last.get("downgraded"):  # Memeriksa apakah langkah terakhir mengalami penurunan tier otomatis.
            notices.append(  # Menambahkan notifikasi info mengenai penyesuaian tier oleh environment.
                (
                    "Penyesuaian Tier Otomatis",  # Menetapkan judul notifikasi downgrade tier.
                    f"Agen meminta Tier {last['tier_requested']}, namun saldo menyesuaikan ke {last['tier_name']} ({fmt_idr(last['price'])}).",  # Menjelaskan perbedaan tier yang diminta dan tier aktual.
                    "info",  # Menetapkan nada notifikasi sebagai info.
                )
            )

        if last.get("streak_darurat", 0) >= 3 and not state.done:  # Memeriksa apakah pengguna/agen memilih Mode Darurat minimal 3 kali beruntun saat simulasi berjalan.
            notices.append(  # Menambahkan peringatan untuk menyelingi dengan Mode Warteg demi menjaga skor gizi.
                (
                    "Jaga Keseimbangan Gizi",  # Menetapkan judul peringatan streak darurat.
                    f"Tercatat {last['streak_darurat']}x berturut-turut memilih Mode Darurat. Jika saldo memungkinkan, sisipkan Mode Warteg agar skor kesehatan tetap terjaga.",  # Mengingatkan risiko streak Mode Darurat beruntun.
                    "warning",  # Menetapkan nada notifikasi sebagai warning.
                )
            )

        if last.get("event_kiriman", 0.0) > 0:  # Memeriksa apakah terjadi event kiriman uang tambahan pada langkah terakhir.
            notices.append(  # Menambahkan notifikasi sukses pemasukan uang kiriman.
                (
                    "Event Kiriman Uang",  # Menetapkan judul notifikasi kiriman uang.
                    f"Saldo bertambah {fmt_idr(last['event_kiriman'])} dari kiriman tengah bulan.",  # Menampilkan nominal tambahan saldo dari event kiriman.
                    "success",  # Menetapkan nada notifikasi sebagai success.
                )
            )
        if last.get("event_pengeluaran", 0.0) > 0:  # Memeriksa apakah terjadi event pengeluaran mendadak pada langkah terakhir.
            notices.append(  # Menambahkan notifikasi peringatan pengeluaran mendadak.
                (
                    "Event Pengeluaran Mendadak",  # Menetapkan judul notifikasi pengeluaran mendadak.
                    f"Ada pengeluaran tak terduga sebesar {fmt_idr(last['event_pengeluaran'])}.",  # Menampilkan nominal biaya tak terduga yang terpotong.
                    "warning",  # Menetapkan nada notifikasi sebagai warning.
                )
            )

    for title, msg, tone in notices:  # Mengiterasi seluruh notifikasi yang terkumpul untuk dirender ke layar.
        bg, fg = STATUS_TONES[tone]  # Mengambil pasangan warna latar dan teks sesuai nada notifikasi.
        st.markdown(  # Merender satu kotak banner notifikasi dengan teks yang sudah di-escape.
            f"<div style='background:{bg};color:{fg};border-radius:12px;padding:10px 14px;"  # Membuka kotak notifikasi dengan sudut membulat dan warna semantik.
            f"margin-top:10px;font-size:13px;line-height:19px;'>"  # Mengatur jarak atas dan tipografi isi notifikasi.
            f"<strong>{html.escape(title)}:</strong> {html.escape(msg)}"  # Menyisipkan judul tebal dan isi pesan notifikasi secara aman.
            f"</div>",  # Menutup kotak notifikasi.
            unsafe_allow_html=True,  # Mengizinkan rendering HTML kotak notifikasi.
        )


def _render_controls(state: SimulationState) -> None:  # Mendefinisikan fungsi perender tombol kontrol simulasi otomatis maupun mode manual.
    cfg = state.config  # Mengambil konfigurasi simulasi aktif.
    st.markdown("#### Kontrol Simulasi")  # Menampilkan subjudul bagian kontrol simulasi.

    if cfg.policy_type != "manual":  # Memeriksa apakah mode yang aktif adalah simulasi otomatis oleh agen/baseline.
        c1, c2, c3, c4 = st.columns([2.0, 1.0, 1.0, 1.0], gap="small")  # Membagi baris tombol kontrol otomatis menjadi empat kolom.
        with c1:  # Membuka kolom pertama untuk tombol simulasi penuh satu bulan.
            if st.button(  # Merender tombol utama Simulasikan 1 Bulan.
                "Simulasikan 1 Bulan",  # Menetapkan label tombol utama.
                type="primary",  # Memberi gaya tombol primer berwarna hijau gelap.
                disabled=state.done,  # Menonaktifkan tombol jika simulasi bulan ini sudah selesai.
                width="stretch",  # Mengatur lebar tombol memenuhi kolomnya.
                key="btn_run_month",  # Menetapkan kunci session_state tombol simulasi satu bulan.
            ):
                run_full_month(state)  # Menjalankan simulasi penuh hingga episode berakhir.
                st.rerun()  # Memicu render ulang UI agar hasil simulasi langsung tampil.
        with c2:  # Membuka kolom kedua untuk tombol maju satu waktu makan.
            if st.button(  # Merender tombol langkah +1 Makan.
                "+1 Makan",  # Menetapkan label tombol langkah tunggal.
                disabled=state.done,  # Menonaktifkan tombol setelah simulasi berakhir.
                width="stretch",  # Mengatur lebar tombol memenuhi kolom.
                key="btn_step_meal",  # Menetapkan kunci session_state tombol +1 Makan.
            ):
                step_once(state)  # Memajukan simulasi sebanyak satu langkah makan.
                st.rerun()  # Memicu render ulang UI untuk memperbarui tampilan.
        with c3:  # Membuka kolom ketiga untuk tombol maju satu hari penuh.
            if st.button(  # Merender tombol langkah +1 Hari.
                "+1 Hari",  # Menetapkan label tombol langkah harian.
                disabled=state.done,  # Menonaktifkan tombol setelah simulasi berakhir.
                width="stretch",  # Mengatur lebar tombol memenuhi kolom.
                key="btn_step_day",  # Menetapkan kunci session_state tombol +1 Hari.
            ):
                step_day(state)  # Menyelesaikan seluruh sisa slot makan pada hari berjalan.
                st.rerun()  # Memicu render ulang UI untuk memperbarui tampilan.
        with c4:  # Membuka kolom keempat untuk tombol reset episode simulasi.
            if st.button(  # Merender tombol Reset episode di area kontrol utama.
                "Reset",  # Menetapkan label tombol Reset.
                width="stretch",  # Mengatur lebar tombol memenuhi kolom.
                key="btn_reset_main",  # Menetapkan kunci session_state tombol reset utama.
            ):
                st.session_state[STATE_KEY] = create_simulation(cfg)  # Membuat ulang state simulasi baru di session_state.
                st.rerun()  # Memicu render ulang UI dengan state yang bersih.
        return  # Mengakhiri fungsi lebih awal karena kontrol otomatis sudah dirender.

    # Manual Play Mode (uses affordable_tiers / action_masks)
    afford = state.env.affordable_tiers()  # Memeriksa daftar boolean tier mana saja yang dapat dibeli dengan saldo saat ini.
    cat = state.env.catalog  # Mengambil referensi katalog menu dari environment untuk membaca rentang harga tiap tier.
    cols = st.columns([1.2, 1.2, 1.2, 0.9], gap="small")  # Membagi baris kontrol manual menjadi tiga tombol tier dan satu tombol reset.
    tier_meta = [  # Menyusun metadata tombol untuk masing-masing pilihan tier manual.
        (0, "Mode Darurat", f"{fmt_idr(cat.min_price[0])} - {fmt_idr(cat.max_price[0])}"),  # Informasi tombol manual untuk Tier 0 beserta rentang harganya.
        (1, "Mode Warteg", f"{fmt_idr(cat.min_price[1])} - {fmt_idr(cat.max_price[1])}"),  # Informasi tombol manual untuk Tier 1 beserta rentang harganya.
        (2, "Mode Sehat / Sultan", f"{fmt_idr(cat.min_price[2])} - {fmt_idr(cat.max_price[2])}"),  # Informasi tombol manual untuk Tier 2 beserta rentang harganya.
    ]

    for idx, label, price_range in tier_meta:  # Mengiterasi ketiga pilihan tier untuk merender tombol manualnya.
        with cols[idx]:  # Membuka kolom sesuai indeks tier.
            can_buy = bool(afford[idx]) and not state.done  # Menentukan apakah tier ini dapat dipilih berdasarkan kecukupan saldo dan status episode.
            btn_type = "primary" if (idx == 1 and can_buy) else "secondary"  # Menjadikan tombol Mode Warteg sebagai tombol primer ketika tersedia.
            if st.button(  # Merender tombol pilihan tier manual beserta rentang harganya.
                f"{label} ({price_range})",  # Menampilkan nama tier dan rentang harga pada label tombol.
                type=btn_type,  # Mengatur gaya tombol primer atau sekunder.
                disabled=not can_buy,  # Menonaktifkan tombol jika saldo tidak cukup atau episode sudah selesai.
                width="stretch",  # Mengatur lebar tombol memenuhi kolom.
                key=f"btn_manual_t{idx}",  # Menetapkan kunci session_state unik per tombol tier manual.
            ):
                step_once(state, manual_action=idx)  # Menjalankan satu langkah makan menggunakan aksi pilihan pengguna.
                st.rerun()  # Memicu render ulang UI setelah langkah manual dijalankan.
            if not state.done and not afford[idx]:  # Memeriksa jika simulasi belum selesai namun saldo kurang untuk tier ini.
                st.caption(f"Saldo kurang (min {fmt_idr(cat.min_price[idx])})")  # Menampilkan keterangan batas harga minimum tier di bawah tombol yang nonaktif.

    with cols[3]:  # Membuka kolom keempat untuk tombol reset pada mode manual.
        if st.button("Reset", width="stretch", key="btn_manual_reset"):  # Merender tombol Reset mode manual.
            st.session_state[STATE_KEY] = create_simulation(cfg)  # Menginisialisasi ulang episode baru di session_state.
            st.rerun()  # Memicu render ulang UI setelah reset.

    if not state.done and not afford.any():  # Memeriksa kondisi ketika simulasi belum selesai namun saldo tidak cukup untuk tier mana pun.
        if st.button(  # Merender tombol khusus untuk melanjutkan langkah dalam status Puasa.
            "Lanjutkan (Saldo Habis: Puasa)",  # Menetapkan label tombol lanjut saat saldo habis.
            type="primary",  # Menyorot tombol sebagai aksi utama yang tersisa.
            width="stretch",  # Mengatur lebar tombol memenuhi seluruh area kontrol.
            key="btn_manual_skip",  # Menetapkan kunci session_state tombol lanjut puasa.
        ):
            step_once(state, manual_action=0)  # Mengeksekusi langkah ke environment agar diproses sebagai kejadian puasa.
            st.rerun()  # Memicu render ulang UI setelah langkah puasa dijalankan.


def _render_kpi_strip(state: SimulationState) -> None:  # Mendefinisikan fungsi perender empat kartu KPI ringkas progres simulasi.
    env = state.env  # Mengambil instance environment simulasi aktif.
    cfg = state.config  # Mengambil konfigurasi simulasi aktif.
    last = state.history[-1] if state.history else None  # Mengambil catatan langkah terakhir jika tersedia.

    if last is None:  # Menyiapkan teks metrik awal saat simulasi belum mulai melangkah.
        day_val = f"Hari 1 / {cfg.n_days}"  # Menampilkan posisi awal pada hari ke-1.
        day_delta = f"0 / {env.total_steps} langkah"  # Menampilkan progres nol langkah.
        saldo_delta = "Belum ada pengeluaran"  # Menampilkan keterangan belum ada transaksi.
        gizi_delta = f"Target {cfg.target_gizi_min:.0f}/100"  # Menampilkan keterangan target skor kesehatan.
        streak_val = 0  # Mengatur nilai streak darurat awal ke nol.
    else:  # Menyiapkan teks metrik aktual dari catatan langkah terakhir.
        day_val = f"Hari {last['day']} / {cfg.n_days}"  # Menampilkan nomor hari terbaru dari total hari simulasi.
        day_delta = f"{last['slot_label']} • Langkah {last['step']}/{env.total_steps}"  # Menampilkan slot waktu makan terakhir dan progres langkah.
        saldo_delta = f"-{fmt_idr(last['price'])}" if last["price"] > 0 else "Rp0 (Puasa)"  # Menampilkan biaya langkah terakhir atau keterangan Rp0 saat puasa.
        gizi_delta = f"dGizi {last['health_delta']:+.0f} • Target {cfg.target_gizi_min:.0f}"  # Menampilkan perubahan gizi langkah terakhir dan target gizi.
        streak_val = int(last["streak_darurat"])  # Mengambil jumlah streak Mode Darurat beruntun terkini.

    k1, k2, k3, k4 = st.columns(4, gap="medium")  # Membagi strip KPI menjadi empat kolom sejajar.
    with k1:  # Membuka kolom KPI pertama untuk progres hari dan waktu makan.
        st.metric("Hari / Waktu Makan", day_val, delta=day_delta, delta_color="off")  # Menampilkan metrik hari dan subteks progres langkah.
    with k2:  # Membuka kolom KPI kedua untuk sisa saldo dan biaya terakhir.
        st.metric("Sisa Saldo", fmt_idr(env.saldo), delta=saldo_delta, delta_color="off")  # Menampilkan metrik sisa saldo dan biaya langkah terakhir.
    with k3:  # Membuka kolom KPI ketiga untuk skor gizi dan perubahan dGizi terakhir.
        st.metric("Skor Gizi", f"{env.gizi:.0f} / 100", delta=gizi_delta, delta_color="off")  # Menampilkan metrik skor gizi dan dGizi terakhir.
    with k4:  # Membuka kolom KPI keempat untuk jumlah puasa dan indikator titik streak darurat.
        st.metric(  # Merender metrik jumlah puasa dan teks streak darurat.
            "Puasa & Streak Darurat",  # Menetapkan judul metrik puasa dan streak darurat.
            f"{env.n_skip}x puasa",  # Menampilkan total kejadian puasa sepanjang episode.
            delta=f"Streak Darurat: {streak_val}",  # Menampilkan jumlah streak Mode Darurat saat ini.
            delta_color="off",  # Menjaga warna teks delta tetap netral.
        )
        filled_dots = min(max(streak_val, 0), 3)  # Membatasi jumlah titik indikator streak yang menyala antara 0 sampai 3.
        dots_html = "".join(  # Menyusun tiga titik HTML indikator streak Mode Darurat.
            "<span class='fnb-streak-dot fnb-streak-dot--on'></span>"  # Titik menyala amber ketika indeks lebih kecil dari filled_dots.
            if i < filled_dots
            else "<span class='fnb-streak-dot'></span>"  # Titik redup ketika belum terisi oleh streak darurat.
            for i in range(3)  # Mengiterasi tiga titik indikator streak.
        )
        if streak_val == 0:  # Menentukan label keterangan ketika belum ada streak darurat.
            streak_label = "Aman (0/3)"  # Memberi label status aman 0 dari 3.
        elif streak_val < 3:  # Menentukan label keterangan ketika streak darurat masih 1 atau 2 kali.
            streak_label = f"Hemat beruntun ({filled_dots}/3)"  # Memberi label hemat beruntun di bawah ambang 3.
        else:  # Menentukan label peringatan ketika streak darurat sudah mencapai 3 atau lebih.
            streak_label = f"Selingi Warteg ({streak_val}/3)"  # Menyarankan untuk menyelingi dengan Mode Warteg.
        st.markdown(  # Merender deretan titik indikator dan label status streak di bawah metrik keempat.
            f'<div class="fnb-streak-row">{dots_html}'  # Membuka baris indikator streak beserta tiga titiknya.
            f'<span style="font-size:12px;font-weight:600;color:{PALETTE["text_muted"]};">{html.escape(streak_label)}</span>'  # Menampilkan teks keterangan status streak yang sudah di-escape.
            f'</div>',  # Menutup baris indikator streak.
            unsafe_allow_html=True,  # Mengizinkan rendering HTML indikator streak.
        )


def _render_today_slots(state: SimulationState) -> None:  # Mendefinisikan fungsi perender kartu menu untuk setiap slot makan hari tampilan aktif.
    slots = get_today_slots(state)  # Mengambil daftar data slot makan untuk hari tampilan saat ini.
    day_num = slots[0]["day"]  # Mengambil nomor hari tampilan dari slot pertama.
    st.markdown(f"#### Menu Hari ke-{day_num}")  # Menampilkan subjudul bagian kartu menu harian.

    cols = st.columns(len(slots), gap="medium")  # Membagi baris kartu menjadi 2 atau 3 kolom sesuai pola makan harian.
    for col, s in zip(cols, slots):  # Mengiterasi setiap pasangan kolom Streamlit dan data slot makan.
        pending = bool(s.get("pending", False))  # Memeriksa apakah slot ini masih berstatus menunggu.
        skipped = bool(s.get("skipped", False))  # Memeriksa apakah slot ini dilewati sebagai puasa.
        style = _tier_badge_style(s.get("tier_used"), skipped=skipped, pending=pending)  # Mengambil gaya badge warna sesuai status slot.
        s_icon_key = slot_icon_name(str(s["slot_label"]))  # Mengambil nama ikon SVG untuk waktu makan Pagi, Siang, atau Malam.
        s_icon_html = render_icon_img(s_icon_key, size=20, alt="") if s_icon_key else ""  # Merender ikon waktu makan berukuran 20 piksel.

        with col:  # Membuka kolom kartu untuk slot waktu makan saat ini.
            if pending:  # Memeriksa apakah slot ini belum memiliki pilihan menu.
                st.markdown(  # Merender kartu placeholder bergaris putus-putus untuk slot yang masih menunggu.
                    f'<div class="fnb-card" style="min-height:170px;border:1px dashed {PALETTE["border"]};box-shadow:none;">'  # Membuka kartu placeholder berbatas garis putus-putus.
                    f'<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">'  # Membuka baris atas kartu berisi ikon slot dan badge Menunggu.
                    f'<span style="display:inline-flex;align-items:center;gap:8px;font-size:15px;font-weight:700;color:{PALETTE["text"]};">'  # Membuka pembungkus ikon dan nama slot makan.
                    f'{s_icon_html}{html.escape(str(s["slot_label"]))}</span>'  # Menyisipkan ikon dan nama waktu makan.
                    f'<span class="fnb-pill" style="background:{style["bg"]};color:{style["text"]};">{html.escape(style["label"])}</span>'  # Menampilkan pill badge status Menunggu.
                    f'</div>'  # Menutup baris atas kartu placeholder.
                    f'<div style="margin-top:26px;font-size:14px;color:{PALETTE["text_muted"]};">'  # Membuka blok keterangan slot masih kosong.
                    f'Belum ada pilihan menu untuk slot ini.</div></div>',  # Menampilkan pesan belum ada menu lalu menutup kartu placeholder.
                    unsafe_allow_html=True,  # Mengizinkan rendering HTML kartu placeholder slot.
                )
            else:  # Menangani slot makan yang sudah dieksekusi dan memiliki detail menu atau status puasa.
                dg = float(s.get("health_delta", 0.0))  # Mengambil nilai perubahan skor gizi dari slot ini.
                dg_color = PALETTE["primary_text"] if dg > 0 else (PALETTE["error"] if skipped else "#92400E")  # Memilih warna teks dGizi sesuai arah perubahan gizi dan status puasa.
                t_icon_key = tier_icon_name(s.get("tier_used"), skipped=skipped)  # Mengambil nama ikon SVG untuk tier terpakai atau puasa.
                t_icon_html = render_icon_img(t_icon_key, size=24, alt="") if t_icon_key else ""  # Merender ikon tier berukuran 24 piksel.
                rice_pill = (  # Merender badge +Nasi Putih hanya jika lauk/sayur disertai nasi dan tidak puasa.
                    render_plus_nasi_pill()  # Memanggil pembangun HTML badge +Nasi Putih.
                    if (bool(s.get("paired_with_rice")) and not skipped)
                    else ""  # Mengosongkan badge nasi jika tidak dipasangkan atau sedang puasa.
                )
                st.markdown(  # Merender kartu detail menu lengkap beserta harga, dGizi, dan chip makronutrisi.
                    f'<div class="fnb-card" style="min-height:170px;">'  # Membuka kartu menu harian bergaya Fresh Nutri-Bento.
                    f'<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">'  # Membuka baris atas kartu berisi waktu makan dan badge tier.
                    f'<span style="display:inline-flex;align-items:center;gap:8px;font-size:15px;font-weight:700;color:{PALETTE["text"]};">'  # Membuka pembungkus ikon dan label slot.
                    f'{s_icon_html}{html.escape(str(s["slot_label"]))}</span>'  # Menyisipkan ikon dan nama waktu makan.
                    f'<span class="fnb-pill" style="background:{style["bg"]};color:{style["text"]};">{html.escape(style["label"])}</span>'  # Menampilkan badge kategori tier atau status puasa.
                    f'</div>'  # Menutup baris atas kartu.
                    f'<div style="margin-top:12px;display:flex;align-items:center;gap:10px;min-height:44px;">'  # Membuka baris ikon tier dan nama hidangan.
                    f'{t_icon_html}'  # Menyisipkan ikon kategori tier di sisi kiri nama menu.
                    f'<span style="font-size:15px;font-weight:600;line-height:21px;color:{PALETTE["text"]};">'  # Membuka teks nama menu makanan.
                    f'{html.escape(str(s["name"]))}</span></div>'  # Menyisipkan nama menu yang di-escape dan menutup baris nama menu.
                    f'<div class="tabular-nums" style="margin-top:8px;display:flex;justify-content:space-between;align-items:center;gap:8px;font-size:13px;font-weight:600;">'  # Membuka baris harga menu dan nilai dGizi.
                    f'<span style="color:{PALETTE["text"]};">{fmt_idr(float(s["price"]))}</span>'  # Menampilkan harga hidangan dalam format Rupiah.
                    f'<span style="color:{dg_color};">dGizi {dg:+.0f}</span></div>'  # Menampilkan perubahan skor gizi bertanda plus/minus.
                    f'<div style="margin-top:10px;display:flex;gap:6px;flex-wrap:wrap;align-items:center;">'  # Membuka baris chip kalori dan makronutrisi.
                    f'{rice_pill}'  # Menyisipkan badge +Nasi Putih bila berlaku.
                    f'<span class="fnb-macro-chip">{float(s["calories"]):.0f} kkal</span>'  # Menampilkan chip total kalori hidangan.
                    f'<span class="fnb-macro-chip"><span style="color:{MACROS["carbs"]};">&bull;</span> K {float(s["carbohydrate"]):.1f} g</span>'  # Menampilkan chip kandungan karbohidrat.
                    f'<span class="fnb-macro-chip"><span style="color:{MACROS["protein"]};">&bull;</span> P {float(s["proteins"]):.1f} g</span>'  # Menampilkan chip kandungan protein.
                    f'<span class="fnb-macro-chip"><span style="color:{MACROS["fat"]};">&bull;</span> L {float(s["fat"]):.1f} g</span>'  # Menampilkan chip kandungan lemak.
                    f'</div></div>',  # Menutup baris chip nutrisi dan kartu menu harian.
                    unsafe_allow_html=True,  # Mengizinkan rendering HTML kartu slot menu harian.
                )


def _render_trajectory_chart(state: SimulationState, df_hist: pd.DataFrame) -> None:  # Mendefinisikan fungsi perender grafik garis tren saldo uang dan skor gizi.
    st.markdown("#### Tren Saldo Uang vs Skor Kesehatan (Hari ke-1 sampai ke-30)")  # Menampilkan subjudul bagian grafik tren bulanan.
    fig = make_subplots(specs=[[{"secondary_y": True}]])  # Membuat kanvas grafik Plotly dengan dua sumbu vertikal.

    hover_text = [  # Menyusun teks tooltip detail per langkah makan untuk ditampilkan saat kursor diarahkan ke grafik.
        (  # Memformat ringkasan hari, waktu, nama menu, sisa saldo, dan skor gizi dalam satu string HTML.
            f"Hari {int(r.day)} ({html.escape(str(r.slot_label))})<br>"  # Menampilkan hari dan waktu makan pada baris pertama tooltip.
            f"Menu: {html.escape(str(r.name))}<br>"  # Menampilkan nama menu yang di-escape pada baris kedua tooltip.
            f"Saldo: {fmt_idr(r.saldo)}<br>"  # Menampilkan sisa saldo dalam format Rupiah.
            f"Skor Gizi: {r.gizi:.0f}/100"  # Menampilkan skor gizi dari skala 100.
        )
        for r in df_hist.itertuples()  # Mengiterasi setiap langkah di DataFrame riwayat.
    ]

    fig.add_trace(  # Menambahkan garis tren sisa saldo uang pada sumbu Y utama.
        go.Scatter(  # Membuat seri garis spline untuk Sisa Saldo.
            x=df_hist["step"],  # Memetakan nomor langkah makan ke sumbu X.
            y=df_hist["saldo"],  # Memetakan nilai sisa saldo ke sumbu Y kiri.
            name="Sisa Saldo (Rp)",  # Menetapkan nama seri saldo di legenda.
            mode="lines",  # Menampilkan seri sebagai garis halus tanpa titik.
            line=dict(color=PALETTE["teal"], width=2.8, shape="spline", smoothing=0.35),  # Mengatur warna teal, ketebalan garis, dan kelengkungan spline.
            hovertext=hover_text,  # Memasok teks tooltip khusus untuk tiap titik langkah.
            hoverinfo="text",  # Menampilkan hanya teks kustom pada tooltip hover.
        ),
        secondary_y=False,  # Mengikat seri saldo ke sumbu Y sebelah kiri.
    )

    fig.add_trace(  # Menambahkan garis tren skor gizi pada sumbu Y sekunder.
        go.Scatter(  # Membuat seri garis spline untuk Skor Gizi.
            x=df_hist["step"],  # Memetakan nomor langkah makan ke sumbu X.
            y=df_hist["gizi"],  # Memetakan nilai skor gizi ke sumbu Y kanan.
            name="Skor Gizi (0-100)",  # Menetapkan nama seri skor gizi di legenda.
            mode="lines",  # Menampilkan seri sebagai garis halus.
            line=dict(color=PALETTE["primary"], width=2.8, shape="spline", smoothing=0.35),  # Mengatur warna hijau primer, ketebalan garis, dan kelengkungan spline.
            hovertext=hover_text,  # Memasok teks tooltip yang sama untuk keselarasan hover.
            hoverinfo="text",  # Menampilkan hanya teks kustom pada tooltip hover.
        ),
        secondary_y=True,  # Mengikat seri skor gizi ke sumbu Y sebelah kanan.
    )

    fig.add_hline(  # Menambahkan garis horizontal putus-putus sebagai penanda target skor kesehatan minimum.
        y=state.config.target_gizi_min,  # Memposisikan garis pada nilai target_gizi_min dari konfigurasi.
        line_dash="dash",  # Menggunakan gaya garis putus-putus.
        line_color=PALETTE["primary_text"],  # Memberi warna hijau tua pada garis target.
        line_width=1.5,  # Menetapkan ketebalan garis target.
        annotation_text=f"Target ({state.config.target_gizi_min:.0f})",  # Memberikan label teks angka target pada garis.
        annotation_position="top left",  # Menempatkan label teks di sudut kiri atas garis target.
        secondary_y=True,  # Mengikat posisi Y garis target ke sumbu skor gizi di sebelah kanan.
    )
    fig.add_hline(  # Menambahkan garis horizontal bertitik sebagai penanda batas aman skor gizi.
        y=state.config.gizi_aman,  # Memposisikan garis pada nilai batas aman skor gizi (50).
        line_dash="dot",  # Menggunakan gaya garis bertitik.
        line_color=PALETTE["text_muted"],  # Memberi warna abu-abu redup agar tidak menyaingi garis target.
        line_width=1.2,  # Menetapkan ketebalan garis batas aman.
        annotation_text=f"Batas Aman ({state.config.gizi_aman:.0f})",  # Memberikan label teks batas aman pada garis.
        annotation_position="bottom left",  # Menempatkan label teks di sudut kiri bawah garis batas aman.
        secondary_y=True,  # Mengikat posisi Y garis batas aman ke sumbu skor gizi sebelah kanan.
    )

    fig.update_layout(  # Mengatur ukuran, margin, legenda, dan mode hover grafik tren.
        height=340,  # Menetapkan tinggi grafik sebesar 340 piksel.
        margin=dict(l=12, r=12, t=28, b=12),  # Mengatur margin di sekitar kanvas grafik.
        paper_bgcolor="rgba(0,0,0,0)",  # Membuat latar belakang luar transparan.
        plot_bgcolor="rgba(0,0,0,0)",  # Membuat latar belakang plot transparan.
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),  # Menempatkan legenda secara horizontal di atas plot.
        font=dict(family="Plus Jakarta Sans, Inter, sans-serif", color=PALETTE["text"]),  # Menetapkan font standar aplikasi.
        hovermode="x unified",  # Menyatukan tooltip seluruh seri pada posisi sumbu X yang sama.
    )
    fig.update_xaxes(  # Mengatur label dan tampilan garis grid sumbu X.
        title_text="Langkah Makan",  # Menetapkan judul sumbu horizontal.
        showgrid=False,  # Menyembunyikan garis grid vertikal.
        zeroline=False,  # Menyembunyikan garis nol vertikal.
    )
    fig.update_yaxes(  # Mengatur format Rupiah dan garis grid pada sumbu Y kiri untuk saldo.
        title_text="Sisa Saldo (Rp)",  # Menetapkan judul sumbu vertikal kiri.
        secondary_y=False,  # Menerapkan pengaturan ke sumbu Y utama.
        showgrid=True,  # Menampilkan garis grid horizontal untuk saldo.
        gridcolor=PALETTE["border"],  # Menetapkan warna garis grid sesuai token border.
        zeroline=False,  # Menyembunyikan garis nol tambahan.
        tickprefix="Rp",  # Menambahkan awalan Rp pada angka sumbu saldo.
        tickformat=",.0f",  # Memformat angka sumbu dengan pemisah ribuan tanpa desimal.
    )
    fig.update_yaxes(  # Mengatur rentang skala skor gizi pada sumbu Y sebelah kanan.
        title_text="Skor Gizi (0-100)",  # Menetapkan judul sumbu vertikal kanan.
        secondary_y=True,  # Menerapkan pengaturan ke sumbu Y sekunder.
        range=[0, 105],  # Menetapkan batas tampilan sumbu gizi dari 0 sampai 105.
        showgrid=False,  # Menyembunyikan grid sumbu kanan agar tidak bertumpuk dengan grid saldo.
        zeroline=False,  # Menyembunyikan garis nol sumbu kanan.
    )

    st.plotly_chart(fig, width="stretch")  # Merender grafik tren saldo dan skor gizi ke Streamlit.


def _render_end_summary(state: SimulationState) -> None:  # Mendefinisikan fungsi perender banner dan metrik ringkasan akhir bulan.
    summary = build_end_summary(state)  # Menghitung seluruh metrik akhir bulan dan rekomendasi dari state simulasi.
    tone = summary["status_tone"]  # Mengambil kategori nada warna status kelulusan.
    bg, fg = STATUS_TONES.get(tone, (PALETTE["surface"], PALETTE["text"]))  # Mengambil pasangan warna latar dan teks untuk banner akhir bulan.

    st.markdown(  # Merender kartu banner ringkasan hasil akhir bulan beserta rekomendasinya.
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
        unsafe_allow_html=True,  # Mengizinkan rendering HTML banner ringkasan akhir bulan.
    )

    c1, c2, c3, c4 = st.columns(4, gap="medium")  # Membagi baris metrik ringkasan akhir bulan menjadi empat kolom.
    tc = summary["tier_counts"]  # Mengambil kamus jumlah porsi untuk setiap tier dan puasa.
    td = summary["tier_days"]  # Mengambil kamus jumlah hari unik munculnya setiap tier.
    with c1:  # Membuka kolom pertama untuk total pengeluaran akhir bulan.
        st.metric("Total Pengeluaran", fmt_idr(summary["total_spent"]))  # Menampilkan total pengeluaran makan sepanjang simulasi.
    with c2:  # Membuka kolom kedua untuk sisa uang akhir bulan.
        st.metric("Sisa Uang Akhir", fmt_idr(summary["sisa_uang"]))  # Menampilkan sisa saldo uang di akhir episode.
    with c3:  # Membuka kolom ketiga untuk skor kesehatan akhir dan targetnya.
        st.metric(  # Merender metrik skor kesehatan akhir bulan.
            "Skor Kesehatan Akhir",  # Menetapkan judul metrik skor kesehatan akhir.
            f"{summary['gizi_akhir']:.0f} / 100",  # Menampilkan skor gizi akhir dari skala 100.
            delta=f"Target {summary['target_gizi_min']:.0f}/100",  # Menampilkan target skor kesehatan sebagai perbandingan.
            delta_color="off",  # Menjaga warna teks delta tetap netral.
        )
    with c4:  # Membuka kolom keempat untuk komposisi porsi dan jumlah hari per tier.
        st.metric(  # Merender metrik komposisi porsi D/W/S dan rincian harinya.
            "Komposisi Porsi",  # Menetapkan judul metrik komposisi porsi.
            f"D:{tc['darurat']} | W:{tc['warteg']} | S:{tc['sultan']}",  # Menampilkan jumlah porsi Mode Darurat, Warteg, dan Sultan.
            delta=f"Hari: D {td['darurat']} / W {td['warteg']} / S {td['sultan']} / Puasa {summary['n_skip']}x",  # Menampilkan rincian jumlah hari unik tiap tier dan total puasa.
            delta_color="off",  # Menjaga warna teks delta tetap netral.
        )


def _render_meal_log_table(df_hist: pd.DataFrame) -> None:  # Mendefinisikan fungsi perender tabel log harian beserta filter tier-nya.
    st.markdown("#### Tabel Log Harian & Rekomendasi Menu")  # Menampilkan subjudul bagian tabel log harian.
    tier_choices = ["Semua", "Mode Darurat", "Mode Warteg", "Mode Sehat / Sultan", "Puasa"]  # Mendefinisikan daftar pilihan filter tier pada dropdown log.
    selected_tier = st.selectbox(  # Merender dropdown pemilih filter tier untuk tabel log.
        "Filter Tier pada Log",  # Menetapkan label dropdown filter tier.
        options=tier_choices,  # Mengisi pilihan dengan daftar kategori tier dan 'Semua'.
        index=0,  # Menetapkan pilihan awal ke 'Semua'.
        key="sim_log_tier_filter",  # Menetapkan kunci session_state dropdown filter log.
    )

    filtered = df_hist if selected_tier == "Semua" else df_hist[df_hist["tier_name"] == selected_tier]  # Menyaring DataFrame riwayat sesuai kategori tier terpilih.
    display_df = pd.DataFrame(  # Membentuk DataFrame log berformat kolom rapi untuk ditampilkan di tabel.
        {
            "Hari": filtered["day"].astype(int),  # Menyertakan kolom nomor hari sebagai integer.
            "Waktu": filtered["slot_label"],  # Menyertakan kolom label waktu makan.
            "Tier": filtered["tier_name"],  # Menyertakan kolom nama tier atau Puasa.
            "Menu Rekomendasi": filtered["name"],  # Menyertakan kolom nama hidangan yang direkomendasikan.
            "Harga (Rp)": filtered["price"].round(0).astype(int),  # Menyertakan kolom harga menu bulat dalam Rupiah.
            "Kalori (kkal)": filtered["calories"].round(1),  # Menyertakan kolom kalori dibulatkan satu desimal.
            "Protein (g)": filtered["proteins"].round(1),  # Menyertakan kolom protein dibulatkan satu desimal.
            "Lemak (g)": filtered["fat"].round(1),  # Menyertakan kolom lemak dibulatkan satu desimal.
            "Karbo (g)": filtered["carbohydrate"].round(1),  # Menyertakan kolom karbohidrat dibulatkan satu desimal.
            "dGizi": filtered["health_delta"].round(0).astype(int),  # Menyertakan kolom perubahan skor gizi dalam bilangan bulat.
            "Sisa Saldo (Rp)": filtered["saldo"].round(0).astype(int),  # Menyertakan kolom sisa saldo setelah makan.
            "Skor Gizi": filtered["gizi"].round(0).astype(int),  # Menyertakan kolom skor gizi terkini setelah makan.
        }
    )

    st.dataframe(  # Merender tabel log harian interaktif tanpa indeks baris.
        display_df,  # Memasok DataFrame tampilan log harian.
        width="stretch",  # Mengatur lebar tabel mengikuti lebar kontainer halaman.
        hide_index=True,  # Menyembunyikan kolom indeks angka bawaan pandas.
        height=320,  # Menetapkan tinggi tetap tabel sebesar 320 piksel dengan scroll.
    )


def render_simulator_view(state: SimulationState) -> None:  # Mendefinisikan fungsi perender utama untuk Tab 1 Live Simulator.
    """Render Tab 1: Live Simulator."""
    _render_hero_section(state)  # Merender kartu hero sisa saldo, pacing meter, dan cincin skor gizi.
    _render_nori_assistant(state)  # Merender kartu asisten AI Nori di bawah kartu hero.
    _render_notices(state)  # Merender pesan notifikasi fallback, penyesuaian tier, atau event acak terbaru.

    df_hist = history_dataframe(state)  # Mengambil DataFrame riwayat langkah simulasi sejauh ini.
    event_html = build_event_timeline_html(df_hist, state.config.enable_events)  # Menyusun strip HTML riwayat event acak jika tersedia.
    if event_html:  # Memeriksa apakah strip timeline event memiliki konten untuk dirender.
        st.markdown(event_html, unsafe_allow_html=True)  # Merender strip riwayat event acak ke halaman simulator.

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)  # Menambahkan spasi vertikal sebelum tombol kontrol simulasi.
    _render_controls(state)  # Merender tombol kontrol langkah simulasi otomatis atau manual.

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)  # Menambahkan spasi vertikal sebelum strip empat KPI utama.
    _render_kpi_strip(state)  # Merender empat kartu metrik KPI progres simulasi.

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)  # Menambahkan spasi vertikal sebelum kartu slot makan harian.
    _render_today_slots(state)  # Merender kartu menu makan untuk hari yang sedang aktif.

    if df_hist.empty:  # Memeriksa apakah simulasi belum menghasilkan satu pun langkah makan.
        st.markdown(  # Menampilkan kartu panduan keadaan kosong saat simulasi belum berjalan.
            f'<div class="fnb-card" style="margin-top:16px;text-align:center;padding:28px 20px;">'  # Membuka kartu panduan kosong yang rata tengah.
            f'<div style="font-size:18px;font-weight:600;color:{PALETTE["text"]};">'  # Membuka judul pesan simulasi belum berjalan.
            f'Belum ada simulasi berjalan</div>'  # Menampilkan teks judul status kosong.
            f'<div style="font-size:14px;color:{PALETTE["text_muted"]};margin-top:6px;">'  # Membuka deskripsi ajakan untuk memulai simulasi.
            f'Atur uang saku bulanan, target kesehatan, dan pola makan di sidebar, lalu klik '  # Memberi instruksi pengaturan parameter di sidebar.
            f'<strong>Simulasikan 1 Bulan</strong> atau pilih menu secara bertahap.</div></div>',  # Menjelaskan cara memulai simulasi dan menutup kartu kosong.
            unsafe_allow_html=True,  # Mengizinkan rendering HTML kartu status kosong.
        )
    else:  # Menangani tampilan grafik tren, ringkasan akhir, dan tabel log ketika riwayat langkah sudah tersedia.
        if state.done:  # Memeriksa apakah episode simulasi telah berakhir.
            st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)  # Menambahkan spasi vertikal sebelum banner ringkasan akhir bulan.
            _render_end_summary(state)  # Merender ringkasan akhir bulan dan status kelulusan.

        st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)  # Menambahkan spasi vertikal sebelum grafik tren saldo dan gizi.
        _render_trajectory_chart(state, df_hist)  # Merender grafik garis tren sisa saldo dan skor kesehatan.

        st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)  # Menambahkan spasi vertikal sebelum tabel log harian.
        _render_meal_log_table(df_hist)  # Merender tabel log harian beserta filter tier-nya.

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)  # Menambahkan spasi vertikal sebelum bagian penjelas cara kerja agen RL.
    with st.expander("Bagaimana Agen RL Memilih Tier Makan?", expanded=False):  # Membuat bagian lipat penjelasan 3 tier dan sinyal keputusan agen RL.
        st.markdown(  # Merender HTML panduan legenda agen RL dengan rata-rata harga dan dGizi katalog aktif.
            build_agent_legend_html(  # Membangun HTML legenda agen dengan statistik harga dan delta gizi aktual dari katalog.
                mean_prices=state.env.catalog.mean_price,  # Meneruskan pemetaan rata-rata harga per tier dari katalog aktif.
                mean_deltas=state.env.catalog.mean_delta,  # Meneruskan pemetaan rata-rata perubahan gizi per tier dari katalog aktif.
            ),
            unsafe_allow_html=True,  # Mengizinkan rendering HTML panduan legenda agen RL.
        )
