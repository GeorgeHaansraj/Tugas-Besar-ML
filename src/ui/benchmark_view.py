"""
Tab 3: Multi-experiment RL vs Baseline Benchmark view consuming models/*/results.json.
"""  # Mendokumentasikan modul Tab 3 untuk benchmark multi-eksperimen RL versus strategi baseline.
from __future__ import annotations  # Mengaktifkan penundaan evaluasi anotasi tipe Python.

import html  # Mengimpor modul html untuk escaping teks dinamis sebelum disisipkan ke HTML.

import pandas as pd  # Mengimpor pandas untuk menyusun tabel komparasi dan dataframe ekspor CSV.
import plotly.graph_objects as go  # Mengimpor Plotly Graph Objects untuk membuat diagram batang perbandingan metrik.
import streamlit as st  # Mengimpor Streamlit untuk merender filter, metrik, grafik, dan tabel benchmark.

try:  # Memulai blok impor dari namespace src.backend dan src.ui saat dijalankan dari root.
    from src.backend import (  # Mengimpor fungsi pemuat hasil benchmark dan demo rollout dari backend.
        load_all_experiments_benchmark,  # Mengimpor fungsi pemuat rekap seluruh folder eksperimen di models/.
        load_benchmark_results,  # Mengimpor fungsi pemuat satu berkas results.json sebagai cadangan.
        load_demo_episode_text,  # Mengimpor fungsi pembaca aman untuk berkas demo_episode.txt.
    )
    from src.ui.components import build_agent_legend_html  # Mengimpor pembangun HTML panduan 3 tier dan sinyal agen RL.
    from src.ui.styles import PALETTE, TIER_STYLES, fmt_idr  # Mengimpor palet warna, gaya tier, dan pemformat Rupiah.
except ImportError:  # Menangani impor relatif ketika modul dijalankan dari dalam folder src.
    from backend import (  # Mengimpor fungsi pemuat benchmark melalui namespace backend.
        load_all_experiments_benchmark,  # Mengimpor pemuat rekap eksperimen.
        load_benchmark_results,  # Mengimpor pemuat results.json tunggal.
        load_demo_episode_text,  # Mengimpor pembaca teks demo episode.
    )
    from ui.components import build_agent_legend_html  # Mengimpor builder legenda melalui namespace ui.
    from ui.styles import PALETTE, TIER_STYLES, fmt_idr  # Mengimpor token gaya melalui namespace ui.


_POLICY_DISPLAY = {  # Memetakan kode policy dari results.json ke nama tampilan yang rapi di tabel benchmark.
    "rl": "MaskablePPO (RL)",  # Menetapkan label untuk agen MaskablePPO.
    "mc": "Monte-Carlo (RL)",  # Menetapkan label untuk agen Monte-Carlo Tabular.
    "rule_pace_gizi": "Rule Pace-Gizi",  # Menetapkan label untuk strategi heuristik Rule Pace-Gizi.
    "random": "Random Agent",  # Menetapkan label untuk agen acak pembanding.
    "always_0": "Always Tier 0 (Darurat)",  # Menetapkan label untuk baseline selalu Tier 0.
    "always_1": "Always Tier 1 (Warteg)",  # Menetapkan label untuk baseline selalu Tier 1.
    "always_2": "Always Tier 2 (Sultan)",  # Menetapkan label untuk baseline selalu Tier 2.
}

_ALGO_GROUP_COLORS = {  # Memetakan kelompok algoritma dan arsitektur model ke warna seri batangnya.
    "MaskablePPO [64]": PALETTE["primary"],  # Menetapkan warna hijau utama untuk MaskablePPO [64].
    "Deep PPO [64, 64]": PALETTE["forest"],  # Menetapkan warna hijau hutan gelap untuk Deep PPO [64, 64].
    "Monte-Carlo Tabular": PALETTE["teal"],  # Menetapkan warna teal untuk Monte-Carlo Tabular.
}

_EVENT_FILTER_OPTIONS = (  # Mendefinisikan tiga opsi filter skenario event pada bagian rekap lintas eksperimen.
    "Semua",  # Menampilkan seluruh eksperimen baik dengan event mati maupun aktif.
    "Events Off (Statis)",  # Menyaring hanya eksperimen tanpa event acak tengah bulan.
    "Events On (Kiriman & Pengeluaran Acak)",  # Menyaring hanya eksperimen dengan event acak tengah bulan aktif.
)

_POLICY_SHORT_LABELS = {  # Memetakan nama strategi lengkap menjadi label dua baris ringkas pada sumbu X grafik.
    "MaskablePPO (RL)": "MaskablePPO<br>(RL)",  # Memecah label MaskablePPO menjadi dua baris.
    "Monte-Carlo (RL)": "Monte-Carlo<br>(RL)",  # Memecah label Monte-Carlo menjadi dua baris.
    "Rule Pace-Gizi": "Rule<br>Pace-Gizi",  # Memecah label Rule Pace-Gizi menjadi dua baris.
    "Random Agent": "Random<br>Agent",  # Memecah label Random Agent menjadi dua baris.
    "Always Tier 0 (Darurat)": "Always T0<br>(Darurat)",  # Mempersingkat label Always Tier 0 menjadi dua baris.
    "Always Tier 1 (Warteg)": "Always T1<br>(Warteg)",  # Mempersingkat label Always Tier 1 menjadi dua baris.
    "Always Tier 2 (Sultan)": "Always T2<br>(Sultan)",  # Mempersingkat label Always Tier 2 menjadi dua baris.
}


def _format_exp_short_label(row: pd.Series) -> str:  # Mendefinisikan helper pembentuk label sumbu ringkas untuk setiap baris eksperimen.
    """Build a compact horizontal-axis label while keeping full exp_id in hover tooltips."""
    algo = str(row.get("algo", ""))  # Mengambil kode algoritma eksperimen sebagai string.
    net_arch = str(row.get("net_arch", ""))  # Mengambil deskripsi arsitektur model.
    ent_coef = str(row.get("ent_coef", "-"))  # Mengambil nilai ent_coef dalam bentuk string.
    if algo == "mc":  # Memeriksa apakah eksperimen menggunakan metode Monte-Carlo.
        base = "MC"  # Menetapkan singkatan MC untuk algoritma Monte-Carlo.
    elif net_arch == "[64, 64]":  # Memeriksa apakah eksperimen merupakan varian Deep PPO dua layer.
        base = "Deep PPO"  # Menetapkan nama dasar Deep PPO.
    elif ent_coef not in ("-", "0.01", ""):  # Memeriksa apakah PPO memakai nilai ent_coef non-standar.
        base = f"PPO ({ent_coef})"  # Menyertakan nilai ent_coef khusus di dalam label dasar.
    else:  # Menangani varian PPO [64] dengan ent_coef standar 0.01.
        base = "PPO"  # Menetapkan nama dasar PPO.

    parts = [base]  # Memulai daftar bagian penyusun label ringkas.
    if bool(row.get("penalty_streak")):  # Memeriksa apakah penalti streak aktif pada eksperimen tersebut.
        parts.append("Streak")  # Menambahkan penanda Streak ke komponen label.
    parts.append("On" if bool(row.get("enable_events")) else "Off")  # Menambahkan penanda status event On atau Off di akhir label.
    return " • ".join(parts)  # Menggabungkan komponen label dengan pemisah titik tengah.


def _format_policy_short_label(label: str) -> str:  # Mendefinisikan helper pembentuk label dua baris sumbu X untuk tiap strategi.
    """Format strategy labels into compact two-line horizontal labels."""
    if label in _POLICY_SHORT_LABELS:  # Memeriksa apakah label sudah memiliki padanan singkat di _POLICY_SHORT_LABELS.
        return _POLICY_SHORT_LABELS[label]  # Mengembalikan label dua baris yang telah disiapkan.
    return label.replace(" (", "<br>(") if " (" in label else label  # Menyisipkan pemisah baris sebelum tanda kurung jika belum terdaftar.


def _build_comparison_df(results: dict) -> tuple[pd.DataFrame, str]:  # Mendefinisikan fungsi pembangun DataFrame komparasi RL dan baseline dari satu results.json.
    args = results.get("args") or {}  # Mengambil argumen eksperimen dari results.json.
    rl_label = "Monte-Carlo (RL)" if args.get("algo") == "mc" else "MaskablePPO (RL)"  # Menentukan nama tampilan agen RL berdasarkan kode algoritmanya.

    rows = []  # Menyiapkan daftar baris metrik untuk tiap strategi evaluasi.
    for key, metrics in (results.get("baseline") or {}).items():  # Mengiterasi seluruh strategi baseline di dalam results.json.
        if not isinstance(metrics, dict):  # Melewati entri baseline yang tidak berformat kamus metrik.
            continue  # Melanjutkan ke entri baseline berikutnya.
        rows.append(  # Menambahkan baris metrik satu strategi baseline ke daftar rows.
            {
                "key": key,  # Menyimpan kunci internal strategi baseline.
                "Strategi / Policy": _POLICY_DISPLAY.get(key, key),  # Memetakan kunci ke nama tampilan ramah pengguna.
                "Survival Rate (%)": float(metrics.get("survive", 0.0)) * 100.0,  # Mengonversi rasio kelulusan hidup menjadi persentase.
                "Return Rata-rata": float(metrics.get("return", 0.0)),  # Mengambil rata-rata total reward evaluasi.
                "Skor Gizi Akhir": float(metrics.get("gizi_akhir", 0.0)),  # Mengambil rata-rata skor gizi di akhir episode.
                "Sisa Uang Akhir (Rp)": float(metrics.get("sisa_uang", 0.0)),  # Mengambil rata-rata sisa saldo akhir bulan.
                "Rata-rata Puasa": float(metrics.get("puasa", 0.0)),  # Mengambil rata-rata jumlah kejadian puasa per episode.
                "Darurat (%)": float(metrics.get("pakai_t0", 0.0)) * 100.0,  # Mengonversi proporsi Tier 0 menjadi persentase.
                "Warteg (%)": float(metrics.get("pakai_t1", 0.0)) * 100.0,  # Mengonversi proporsi Tier 1 menjadi persentase.
                "Sehat / Sultan (%)": float(metrics.get("pakai_t2", 0.0)) * 100.0,  # Mengonversi proporsi Tier 2 menjadi persentase.
                "is_rl": False,  # Menandai baris ini sebagai strategi baseline non-RL.
            }
        )

    rl_mean = results.get("rl_mean")  # Mengambil kamus rata-rata metrik agen RL dari results.json.
    if isinstance(rl_mean, dict) and rl_mean:  # Memeriksa apakah hasil evaluasi rata-rata RL tersedia dan tidak kosong.
        rows.append(  # Menambahkan baris metrik agen RL ke daftar perbandingan.
            {
                "key": "rl",  # Menyimpan kunci internal 'rl' untuk pengurutan posisi paling awal.
                "Strategi / Policy": rl_label,  # Menyertakan label tampilan agen RL (PPO atau Monte-Carlo).
                "Survival Rate (%)": float(rl_mean.get("survive", 0.0)) * 100.0,  # Mengonversi survival rate RL menjadi persentase.
                "Return Rata-rata": float(rl_mean.get("return", 0.0)),  # Mengambil return rata-rata agen RL.
                "Skor Gizi Akhir": float(rl_mean.get("gizi_akhir", 0.0)),  # Mengambil skor gizi akhir rata-rata agen RL.
                "Sisa Uang Akhir (Rp)": float(rl_mean.get("sisa_uang", 0.0)),  # Mengambil sisa uang akhir rata-rata agen RL.
                "Rata-rata Puasa": float(rl_mean.get("puasa", 0.0)),  # Mengambil rata-rata puasa agen RL.
                "Darurat (%)": float(rl_mean.get("pakai_t0", 0.0)) * 100.0,  # Mengonversi proporsi pemakaian Tier 0 agen RL menjadi persentase.
                "Warteg (%)": float(rl_mean.get("pakai_t1", 0.0)) * 100.0,  # Mengonversi proporsi pemakaian Tier 1 agen RL menjadi persentase.
                "Sehat / Sultan (%)": float(rl_mean.get("pakai_t2", 0.0)) * 100.0,  # Mengonversi proporsi pemakaian Tier 2 agen RL menjadi persentase.
                "is_rl": True,  # Menandai baris ini sebagai agen RL agar disorot di grafik.
            }
        )

    cols = [  # Mendefinisikan urutan kolom baku untuk DataFrame komparasi strategi.
        "key",  # Kolom kunci internal strategi.
        "Strategi / Policy",  # Kolom nama tampilan strategi.
        "Survival Rate (%)",  # Kolom persentase survival rate.
        "Return Rata-rata",  # Kolom rata-rata return evaluasi.
        "Skor Gizi Akhir",  # Kolom rata-rata skor gizi akhir.
        "Sisa Uang Akhir (Rp)",  # Kolom rata-rata sisa uang akhir.
        "Rata-rata Puasa",  # Kolom rata-rata jumlah puasa.
        "Darurat (%)",  # Kolom persentase pemakaian Tier 0.
        "Warteg (%)",  # Kolom persentase pemakaian Tier 1.
        "Sehat / Sultan (%)",  # Kolom persentase pemakaian Tier 2.
        "is_rl",  # Kolom penanda apakah baris merupakan agen RL.
    ]
    if not rows:  # Memeriksa apakah tidak ada baris metrik sama sekali.
        return pd.DataFrame(columns=cols), rl_label  # Mengembalikan DataFrame kosong berkolom baku beserta label RL.

    order = ["rl", "rule_pace_gizi", "random", "always_0", "always_1", "always_2"]  # Menentukan urutan tampilan strategi dari RL hingga baseline statis.
    df = pd.DataFrame(rows, columns=cols)  # Membentuk DataFrame dari daftar baris komparasi.
    df["sort_idx"] = df["key"].map(lambda k: order.index(k) if k in order else 99)  # Memberi bobot urutan berdasarkan daftar order.
    df = df.sort_values("sort_idx").drop(columns=["sort_idx"]).reset_index(drop=True)  # Mengurutkan baris lalu menghapus kolom bantu sort_idx.
    return df, rl_label  # Mengembalikan DataFrame komparasi terurut beserta label agen RL.


def _render_empty_benchmark_state() -> None:  # Mendefinisikan tampilan fallback ketika berkas results.json belum tersedia.
    st.markdown(  # Merender kartu panduan ketika data benchmark tidak ditemukan.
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
        unsafe_allow_html=True,  # Mengizinkan rendering HTML kartu keadaan kosong.
    )
    st.code(  # Menampilkan contoh perintah CLI pelatihan model untuk menghasilkan results.json.
        "python train_baseline.py --algo ppo --timesteps 600000 --seeds 3 --out models/ppo-eventsOff",  # Menuliskan contoh perintah pelatihan MaskablePPO.
        language="bash",  # Menentukan penyorotan sintaks shell pada blok kode.
    )


def _render_cross_experiment_section(bundle: dict) -> list[dict]:  # Mendefinisikan fungsi perender bagian rekap perbandingan lintas seluruh eksperimen.
    summary_rows: list[dict] = bundle.get("summary_rows") or []  # Mengambil daftar baris ringkasan seluruh eksperimen dari bundel.
    if not summary_rows:  # Memeriksa apakah belum ada ringkasan eksperimen untuk ditampilkan.
        return []  # Mengembalikan daftar kosong karena tidak ada eksperimen.

    st.markdown(  # Merender banner judul rekap lintas eksperimen di bagian atas tab benchmark.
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
        unsafe_allow_html=True,  # Mengizinkan rendering HTML banner rekap eksperimen.
    )

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)  # Menambahkan spasi vertikal sebelum baris filter skenario dan algoritma.
    fc1, fc2 = st.columns([1.2, 1.3], gap="medium")  # Membagi baris filter rekap menjadi dua kolom sejajar.
    with fc1:  # Membuka kolom pertama untuk filter skenario event.
        event_filter = st.radio(  # Merender tombol radio horizontal untuk memilih filter status event acak.
            "Filter Skenario Event",  # Menetapkan label kontrol filter event.
            options=_EVENT_FILTER_OPTIONS,  # Mengisi opsi dengan tiga skenario event.
            index=0,  # Menetapkan pilihan awal ke 'Semua'.
            horizontal=True,  # Menampilkan opsi tombol radio secara mendatar.
            key="bench_event_filter",  # Menetapkan kunci session_state untuk filter skenario event.
        )
    with fc2:  # Membuka kolom kedua untuk filter kelompok algoritma dan arsitektur.
        available_groups = [g for g in _ALGO_GROUP_COLORS if any(r["algo_group"] == g for r in summary_rows)]  # Mengambil kelompok algoritma yang benar-benar ada pada data eksperimen.
        if not available_groups:  # Memeriksa jika tidak ada kelompok yang cocok dengan pemetaan warna baku.
            available_groups = sorted({r["algo_group"] for r in summary_rows})  # Mengambil daftar unik nama kelompok langsung dari data.
        algo_filter = st.multiselect(  # Merender filter multiselect untuk memilih kelompok algoritma dan arsitektur.
            "Filter Algoritma & Arsitektur",  # Menetapkan label kontrol filter algoritma.
            options=available_groups,  # Mengisi opsi dengan daftar kelompok algoritma yang tersedia.
            default=available_groups,  # Memilih seluruh kelompok algoritma secara bawaan.
            key="bench_algo_filter",  # Menetapkan kunci session_state untuk filter algoritma.
        )

    filtered = [  # Menyaring baris eksperimen berdasarkan pilihan algoritma dan skenario event.
        r
        for r in summary_rows
        if r["algo_group"] in algo_filter
        and (
            event_filter == "Semua"
            or (event_filter.startswith("Events Off") and not r["enable_events"])
            or (event_filter.startswith("Events On") and r["enable_events"])  # Memastikan hanya baris sesuai kondisi event terpilih yang lolos.
        )
    ]

    if not filtered:  # Memeriksa apakah hasil penyaringan eksperimen kosong.
        st.info("Tidak ada eksperimen yang cocok dengan filter skenario dan algoritma saat ini.")  # Menampilkan informasi saat filter tidak menghasilkan eksperimen.
        return []  # Mengembalikan daftar kosong.

    best_ret_row = max(filtered, key=lambda r: r["return"])  # Mencari eksperimen dengan rata-rata return tertinggi di hasil filter.
    best_surv_row = max(filtered, key=lambda r: r["survive"])  # Mencari eksperimen dengan survival rate tertinggi.
    best_gizi_row = max(filtered, key=lambda r: r["gizi_akhir"])  # Mencari eksperimen dengan skor gizi akhir tertinggi.
    best_delta_row = max(filtered, key=lambda r: r["delta_vs_rule"])  # Mencari eksperimen dengan keunggulan return terbesar atas Rule Pace-Gizi.

    k1, k2, k3, k4 = st.columns(4, gap="medium")  # Membagi baris KPI ringkasan rekap menjadi empat kolom.
    with k1:  # Membuka kolom metrik return RL terbaik.
        st.metric(  # Menampilkan metrik return RL tertinggi beserta ID eksperimen pemenangnya.
            "Return RL Terbaik",  # Menetapkan judul metrik return terbaik.
            f"{best_ret_row['return']:.2f}",  # Menampilkan nilai return tertinggi dua desimal.
            delta=best_ret_row["exp_id"],  # Menampilkan ID eksperimen peraih return tertinggi.
            delta_color="off",  # Menjaga warna teks delta tetap netral.
        )
    with k2:  # Membuka kolom metrik survival rate tertinggi.
        st.metric(  # Menampilkan metrik survival rate tertinggi beserta ID eksperimennya.
            "Survival Rate Tertinggi",  # Menetapkan judul metrik survival rate.
            f"{best_surv_row['survive']:.2f}%",  # Menampilkan persentase survival rate tertinggi.
            delta=best_surv_row["exp_id"],  # Menampilkan ID eksperimen peraih survival rate tertinggi.
            delta_color="off",  # Menjaga warna teks delta tetap netral.
        )
    with k3:  # Membuka kolom metrik skor gizi akhir terbaik.
        st.metric(  # Menampilkan metrik skor gizi akhir terbaik beserta ID eksperimennya.
            "Skor Gizi Akhir Terbaik",  # Menetapkan judul metrik skor gizi akhir.
            f"{best_gizi_row['gizi_akhir']:.1f} / 100",  # Menampilkan nilai skor gizi terbaik dari skala 100.
            delta=best_gizi_row["exp_id"],  # Menampilkan ID eksperimen peraih skor gizi tertinggi.
            delta_color="off",  # Menjaga warna teks delta tetap netral.
        )
    with k4:  # Membuka kolom metrik selisih return terbaik melawan baseline heuristik.
        st.metric(  # Menampilkan keunggulan return terbaik dibanding Rule Pace-Gizi.
            "Selisih Terbaik vs Rule",  # Menetapkan judul metrik selisih vs Rule Pace-Gizi.
            f"{best_delta_row['delta_vs_rule']:+.2f}",  # Menampilkan selisih return bertanda plus/minus.
            delta=best_delta_row["exp_id"],  # Menampilkan ID eksperimen dengan selisih terbaik.
            delta_color="off",  # Menjaga warna teks delta tetap netral.
        )

    df_x = pd.DataFrame(filtered).copy()  # Mengonversi daftar eksperimen terfilter menjadi salinan DataFrame.
    df_x["short_label"] = df_x.apply(_format_exp_short_label, axis=1)  # Menambahkan kolom label ringkas untuk sumbu vertikal grafik batang horizontal.
    y_order = list(df_x["short_label"])  # Menyimpan urutan label sumbu Y sesuai urutan tabel eksperimen.
    chart_height = max(340, 110 + len(df_x) * 28)  # Menghitung tinggi grafik dinamis agar batang tidak berdesakan.

    col_l, col_r = st.columns(2, gap="medium")  # Membagi area grafik lintas eksperimen menjadi dua kolom sejajar.

    with col_l:  # Membuka kolom kiri untuk grafik horizontal rata-rata return beserta error bar.
        fig_ret = go.Figure()  # Membuat objek Figure Plotly untuk grafik perbandingan return.
        for group_name, group_color in _ALGO_GROUP_COLORS.items():  # Mengiterasi setiap kelompok algoritma resmi beserta warnanya.
            sub = df_x[df_x["algo_group"] == group_name]  # Menyaring eksperimen milik kelompok algoritma saat ini.
            if sub.empty:  # Melewati kelompok yang tidak memiliki eksperimen pada filter aktif.
                continue  # Melanjutkan ke kelompok algoritma berikutnya.
            fig_ret.add_trace(  # Menambahkan trace batang horizontal untuk kelompok algoritma ini.
                go.Bar(  # Membuat seri batang horizontal dengan error bar standar deviasi.
                    name=group_name,  # Menetapkan nama kelompok pada legenda grafik.
                    orientation="h",  # Mengatur arah batang secara horizontal.
                    y=sub["short_label"],  # Memetakan label ringkas eksperimen ke sumbu Y.
                    x=sub["return"],  # Memetakan nilai rata-rata return ke sumbu X.
                    error_x=dict(  # Menambahkan batang galat standar deviasi pada sumbu X.
                        type="data",  # Menggunakan nilai error langsung dari data array.
                        array=sub["return_std"],  # Memasok nilai standar deviasi return antar seed.
                        visible=True,  # Menampilkan garis error bar pada grafik.
                        color=PALETTE["text_muted"],  # Memberi warna abu-abu redup pada garis error bar.
                        thickness=1.4,  # Mengatur ketebalan garis error bar.
                    ),
                    marker_color=group_color,  # Memberi warna batang sesuai kelompok algoritma.
                    customdata=list(zip(sub["exp_id"], sub["return_std"])),  # Menyematkan ID lengkap dan std return untuk tooltip hover.
                    hovertemplate="<b>%{customdata[0]}</b><br>Return: %{x:.2f} ± %{customdata[1]:.2f}<extra></extra>",  # Menentukan format tooltip detail saat hover.
                )
            )
        extra_groups = [g for g in df_x["algo_group"].unique() if g not in _ALGO_GROUP_COLORS]  # Mendeteksi kelompok algoritma tambahan di luar daftar warna baku.
        for group_name in extra_groups:  # Mengiterasi kelompok algoritma tambahan jika ada.
            sub = df_x[df_x["algo_group"] == group_name]  # Menyaring baris milik kelompok tambahan tersebut.
            fig_ret.add_trace(  # Menambahkan trace batang horizontal untuk kelompok tambahan.
                go.Bar(  # Membuat seri batang horizontal untuk kelompok tambahan.
                    name=group_name,  # Menetapkan nama kelompok pada legenda.
                    orientation="h",  # Mengatur orientasi batang mendatar.
                    y=sub["short_label"],  # Memetakan label ringkas ke sumbu Y.
                    x=sub["return"],  # Memetakan rata-rata return ke sumbu X.
                    error_x=dict(  # Menambahkan batang galat standar deviasi return.
                        type="data",  # Menggunakan nilai langsung dari array standar deviasi.
                        array=sub["return_std"],  # Memasok nilai standar deviasi return.
                        visible=True,  # Menampilkan error bar secara visual.
                        color=PALETTE["text_muted"],  # Menetapkan warna garis error bar.
                        thickness=1.4,  # Menetapkan ketebalan garis error bar.
                    ),
                    marker_color=PALETTE["primary"],  # Memakai warna hijau utama sebagai warna default kelompok tambahan.
                    customdata=list(zip(sub["exp_id"], sub["return_std"])),  # Menyertakan ID eksperimen dan std untuk tooltip.
                    hovertemplate="<b>%{customdata[0]}</b><br>Return: %{x:.2f} ± %{customdata[1]:.2f}<extra></extra>",  # Menentukan format tooltip saat hover.
                )
            )

        max_ret_x = float((df_x["return"] + df_x["return_std"]).max())  # Menghitung batas nilai sumbu X tertinggi termasuk error bar.
        if event_filter != "Semua":  # Menambahkan garis acuan Rule Pace-Gizi hanya ketika skenario event seragam.
            rule_ref = float(df_x["rule_return"].mean())  # Mengambil rata-rata nilai return Rule Pace-Gizi untuk skenario terpilih.
            max_ret_x = max(max_ret_x, rule_ref)  # Memastikan rentang sumbu X tetap memuat posisi garis acuan Rule.
            fig_ret.add_vline(  # Menambahkan garis vertikal acuan performa Rule Pace-Gizi.
                x=rule_ref,  # Memposisikan garis vertikal pada nilai return Rule Pace-Gizi.
                line_dash="dash",  # Menggunakan gaya garis putus-putus.
                line_color=PALETTE["warning"],  # Memberi warna kuning-amber agar kontras terhadap batang hijau.
                line_width=1.8,  # Menetapkan ketebalan garis acuan.
                annotation_text=f"Rule ({rule_ref:.2f})",  # Memberi label teks nilai return Rule pada garis vertikal.
                annotation_position="top right",  # Menempatkan label teks di sudut kanan atas garis acuan.
            )
        fig_ret.update_layout(  # Mengatur tata letak, margin, dan legenda grafik return lintas eksperimen.
            title=dict(  # Menetapkan judul grafik return lintas eksperimen.
                text="Return Rata-rata Lintas Eksperimen (± Std)",  # Menetapkan teks judul grafik.
                font=dict(size=15, color=PALETTE["text"]),  # Mengatur ukuran dan warna huruf judul.
                y=0.98,  # Memposisikan judul di bagian teratas kanvas grafik.
                yanchor="top",  # Menetapkan jangkar vertikal judul ke tepi atas.
            ),
            barcornerradius=5,  # Memberikan sudut membulat pada ujung batang.
            bargap=0.25,  # Mengatur jarak antar batang eksperimen.
            height=chart_height,  # Menetapkan tinggi dinamis grafik.
            margin=dict(l=12, r=16, t=115, b=16),  # Memberikan ruang atas yang cukup untuk judul dan legenda.
            paper_bgcolor="rgba(0,0,0,0)",  # Membuat latar belakang luar transparan.
            plot_bgcolor="rgba(0,0,0,0)",  # Membuat latar belakang plot transparan.
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),  # Menempatkan legenda secara horizontal di atas plot.
            font=dict(family="Plus Jakarta Sans, Inter, sans-serif", color=PALETTE["text"]),  # Menetapkan font standar aplikasi.
        )
        fig_ret.update_yaxes(  # Mengatur urutan dan tampilan sumbu Y label eksperimen.
            categoryorder="array",  # Mengurutkan kategori sumbu Y berdasarkan array eksplisit.
            categoryarray=y_order,  # Memberikan daftar urutan label ringkas eksperimen.
            autorange="reversed",  # Membalik urutan sehingga eksperimen pertama tampil di baris paling atas.
            showgrid=False,  # Menyembunyikan garis grid horizontal.
            automargin=True,  # Memberi ruang otomatis agar label sumbu Y tidak terpotong.
        )
        fig_ret.update_xaxes(  # Mengatur rentang dan garis bantu sumbu X nilai return.
            range=[0, max(1.0, max_ret_x * 1.12)],  # Menetapkan rentang sumbu X mulai dari 0 dengan kelonggaran 12%.
            showgrid=True,  # Menampilkan garis grid vertikal untuk mempermudah pembacaan angka.
            gridcolor=PALETTE["border"],  # Menetapkan warna garis grid sesuai token border.
            zeroline=False,  # Menyembunyikan garis nol bawaan Plotly.
        )
        st.plotly_chart(fig_ret, width="stretch")  # Merender grafik perbandingan return lintas eksperimen ke kolom kiri.

    with col_r:  # Membuka kolom kanan untuk grafik batang berkelompok Survival Rate dan Skor Gizi Akhir.
        fig_sg = go.Figure()  # Membuat objek Figure Plotly untuk perbandingan survival rate dan skor gizi.
        fig_sg.add_trace(  # Menambahkan trace batang horizontal untuk Survival Rate.
            go.Bar(  # Membuat seri batang Survival Rate dalam persen.
                name="Survival Rate (%)",  # Menetapkan nama seri Survival Rate pada legenda.
                orientation="h",  # Mengatur orientasi batang mendatar.
                y=df_x["short_label"],  # Memetakan label ringkas eksperimen ke sumbu Y.
                x=df_x["survive"],  # Memetakan nilai Survival Rate ke sumbu X.
                marker_color=PALETTE["primary"],  # Memberi warna hijau primer pada batang Survival Rate.
                customdata=df_x["exp_id"],  # Menyematkan ID lengkap eksperimen untuk tooltip.
                hovertemplate="<b>%{customdata}</b><br>Survival: %{x:.2f}%<extra></extra>",  # Menentukan format tooltip nilai survival.
            )
        )
        fig_sg.add_trace(  # Menambahkan trace batang horizontal untuk Skor Gizi Akhir.
            go.Bar(  # Membuat seri batang Skor Gizi Akhir.
                name="Skor Gizi Akhir",  # Menetapkan nama seri Skor Gizi Akhir pada legenda.
                orientation="h",  # Mengatur orientasi batang mendatar.
                y=df_x["short_label"],  # Memetakan label ringkas eksperimen ke sumbu Y.
                x=df_x["gizi_akhir"],  # Memetakan nilai Skor Gizi Akhir ke sumbu X.
                marker_color=PALETTE["teal"],  # Memberi warna teal pada batang Skor Gizi Akhir.
                opacity=0.88,  # Mengatur sedikit transparansi pada batang Skor Gizi Akhir.
                customdata=df_x["exp_id"],  # Menyematkan ID lengkap eksperimen untuk tooltip.
                hovertemplate="<b>%{customdata}</b><br>Skor Gizi: %{x:.1f}/100<extra></extra>",  # Menentukan format tooltip skor gizi akhir.
            )
        )
        fig_sg.update_layout(  # Mengatur tata letak pengelompokan batang dan legenda grafik kanan.
            title=dict(  # Menetapkan judul grafik Survival Rate dan Skor Gizi Akhir.
                text="Survival Rate (%) & Skor Gizi Akhir",  # Menetapkan teks judul grafik kanan.
                font=dict(size=15, color=PALETTE["text"]),  # Mengatur ukuran dan warna huruf judul.
                y=0.98,  # Memposisikan judul di tepi atas kanvas grafik.
                yanchor="top",  # Menetapkan jangkar vertikal judul ke atas.
            ),
            barmode="group",  # Menampilkan kedua metrik berdampingan per eksperimen.
            barcornerradius=4,  # Memberikan sudut sedikit membulat pada batang.
            bargap=0.22,  # Mengatur jarak antar kelompok eksperimen.
            bargroupgap=0.08,  # Mengatur jarak antara dua batang di dalam satu kelompok.
            height=chart_height,  # Menyamakan tinggi grafik dengan grafik return di sebelah kiri.
            margin=dict(l=12, r=16, t=115, b=16),  # Menyamakan margin dengan grafik sebelah kiri.
            paper_bgcolor="rgba(0,0,0,0)",  # Membuat latar belakang luar transparan.
            plot_bgcolor="rgba(0,0,0,0)",  # Membuat latar belakang plot transparan.
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),  # Menempatkan legenda secara horizontal di atas plot.
            font=dict(family="Plus Jakarta Sans, Inter, sans-serif", color=PALETTE["text"]),  # Menetapkan font standar aplikasi.
        )
        fig_sg.update_yaxes(  # Menyamakan urutan label eksperimen di sumbu Y dengan grafik sebelah kiri.
            categoryorder="array",  # Mengurutkan kategori sesuai array eksplisit.
            categoryarray=y_order,  # Memberikan urutan label ringkas eksperimen.
            autorange="reversed",  # Membalik urutan sumbu Y dari atas ke bawah.
            showgrid=False,  # Menyembunyikan garis grid horizontal.
            automargin=True,  # Memberikan ruang margin otomatis untuk label sumbu Y.
        )
        fig_sg.update_xaxes(range=[0, 108], showgrid=True, gridcolor=PALETTE["border"], zeroline=False)  # Mengatur rentang skala persentase dan skor 0 sampai 108 dengan grid vertikal.
        st.plotly_chart(fig_sg, width="stretch")  # Merender grafik Survival Rate dan Skor Gizi Akhir ke kolom kanan.

    rekap_df = pd.DataFrame(  # Membentuk DataFrame tabel rekapitulasi seluruh eksperimen terfilter.
        {
            "Eksperimen": df_x["exp_id"],  # Menyertakan ID folder eksperimen.
            "Algo": df_x["algo_group"],  # Menyertakan nama kelompok algoritma dan arsitektur.
            "Events": df_x["enable_events"].map(lambda v: "On" if v else "Off"),  # Mengubah boolean status event menjadi teks On atau Off.
            "Streak Penalty": df_x["penalty_streak"].map(lambda v: "Ya" if v else "Tidak"),  # Mengubah boolean penalti streak menjadi teks Ya atau Tidak.
            "ent_coef": df_x["ent_coef"],  # Menyertakan nilai koefisien entropi model.
            "Survival (%)": df_x["survive"].round(2),  # Menyertakan survival rate dibulatkan dua desimal.
            "Return": df_x["return"].round(2),  # Menyertakan return rata-rata dibulatkan dua desimal.
            "Std Return": df_x["return_std"].round(2),  # Menyertakan standar deviasi return dibulatkan dua desimal.
            "Skor Gizi": df_x["gizi_akhir"].round(1),  # Menyertakan skor gizi akhir dibulatkan satu desimal.
            "Sisa Uang (Rp)": df_x["sisa_uang"].round(0).astype(int),  # Menyertakan sisa uang akhir dalam bilangan bulat Rupiah.
            "Puasa": df_x["puasa"].round(2),  # Menyertakan rata-rata jumlah puasa dibulatkan dua desimal.
            "T0/T1/T2 (%)": [  # Menyusun string ringkasan persentase komposisi tier T0/T1/T2 tiap eksperimen.
                f"{r.pakai_t0:.0f}/{r.pakai_t1:.0f}/{r.pakai_t2:.0f}" for r in df_x.itertuples()  # Memformat persentase ketiga tier dipisahkan garis miring.
            ],
            "Rule Return": df_x["rule_return"].round(2),  # Menyertakan return baseline Rule Pace-Gizi pada skenario yang sama.
            "Selisih vs Rule": df_x["delta_vs_rule"].round(2),  # Menyertakan selisih return RL terhadap Rule Pace-Gizi.
            "Best Seed": df_x["best_seed"].astype(int),  # Menyertakan nomor seed terbaik masing-masing eksperimen.
        }
    )

    st.dataframe(rekap_df, width="stretch", hide_index=True)  # Merender tabel rekapitulasi lintas eksperimen tanpa kolom indeks.
    st.download_button(  # Merender tombol unduh tabel rekap eksperimen dalam format CSV.
        label="Unduh Rekap Eksperimen (CSV)",  # Menetapkan label tombol unduh CSV rekap.
        data=rekap_df.to_csv(index=False).encode("utf-8"),  # Mengonversi tabel rekap menjadi bytes CSV UTF-8.
        file_name="rekap_eksperimen_rl.csv",  # Menetapkan nama berkas unduhan bawaan.
        mime="text/csv",  # Menetapkan tipe MIME berkas sebagai CSV.
        key="bench_download_csv",  # Menetapkan kunci session_state tombol unduh rekap benchmark.
    )
    return filtered  # Mengembalikan daftar baris eksperimen terfilter untuk digunakan oleh pemilih detail di bawahnya.


def _render_experiment_detail(results: dict, exp_meta: dict | None = None) -> None:  # Mendefinisikan fungsi perender rincian evaluasi satu eksperimen melawan 5 baseline.
    df_comp, rl_label = _build_comparison_df(results)  # Membentuk DataFrame perbandingan RL dengan strategi baseline dari results.json.
    if df_comp.empty:  # Memeriksa apakah results.json belum memiliki data metrik apa pun.
        st.info("Berkas results.json belum memiliki metrik baseline maupun RL.")  # Menampilkan pesan info jika metrik tidak tersedia.
        return  # Menghentikan rendering detail eksperimen lebih awal.

    rl_mean = results.get("rl_mean") or {}  # Mengambil kamus metrik rata-rata RL dari results.json.
    rl_std = results.get("rl_std") or {}  # Mengambil kamus standar deviasi metrik RL dari results.json.
    args = results.get("args") or {}  # Mengambil kamus parameter pelatihan dan evaluasi dari results.json.

    if exp_meta is not None:  # Menampilkan deretan badge metadata hyperparameter jika metadata eksperimen tersedia.
        ent_txt = "-" if exp_meta["algo"] == "mc" else f"ent_coef {exp_meta['ent_coef']}"  # Menyusun teks ent_coef untuk PPO atau strip untuk Monte-Carlo.
        ev_txt = "Events On" if exp_meta["events"] else "Events Off"  # Menyusun teks status event acak eksperimen.
        streak_txt = "Streak Penalty Aktif" if exp_meta["penalty_streak"] else "Tanpa Streak Penalty"  # Menyusun teks status penalti streak darurat.
        steps_txt = (  # Menyusun teks lama pelatihan dalam episode untuk MC atau timesteps untuk PPO.
            f"{int(args.get('episodes') or 30_000):,} episode"  # Memformat jumlah episode pelatihan Monte-Carlo.
            if exp_meta["algo"] == "mc"
            else f"{int(args.get('timesteps') or 600_000):,} timesteps"  # Memformat jumlah timesteps pelatihan PPO.
        )
        pills = [  # Mengumpulkan seluruh string informasi konfigurasi model untuk dijadikan badge.
            f"Arsitektur: {exp_meta['net_arch']}",  # Menyertakan informasi arsitektur jaringan atau tabel state.
            steps_txt,  # Menyertakan total langkah atau episode pelatihan.
            ent_txt,  # Menyertakan nilai ent_coef atau tanda strip.
            ev_txt,  # Menyertakan status event acak.
            streak_txt,  # Menyertakan status penalti streak.
            f"Best Seed: {exp_meta['best_seed']}",  # Menyertakan nomor seed terbaik.
        ]
        pills_html = "".join(  # Menggabungkan seluruh badge HTML dari daftar pills.
            f'<span class="fnb-pill" style="background:{PALETTE["surface_alt"]};color:{PALETTE["text"]};">'  # Membuka span badge pill netral untuk setiap metadata eksperimen.
            f"{html.escape(p)}</span>"  # Menyisipkan teks metadata yang telah di-escape lalu menutup span.
            for p in pills  # Mengiterasi setiap item teks di daftar pills.
        )
        st.markdown(  # Merender deretan pill metadata hyperparameter di atas kartu evaluasi offline.
            f'<div style="display:flex;flex-wrap:wrap;gap:8px;margin:8px 0 10px 0;">{pills_html}</div>',  # Membungkus deretan pill dalam container flex yang rapi.
            unsafe_allow_html=True,  # Mengizinkan rendering HTML deretan badge metadata.
        )

    st.markdown(  # Merender kartu judul bagian detail evaluasi offline satu eksperimen.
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
        unsafe_allow_html=True,  # Mengizinkan rendering HTML kartu header detail evaluasi.
    )

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)  # Menambahkan spasi vertikal sebelum baris empat metrik KPI detail.
    c1, c2, c3, c4 = st.columns(4, gap="medium")  # Membagi baris KPI eksperimen terpilih menjadi empat kolom.
    with c1:  # Membuka kolom KPI pertama untuk persentase survival rate.
        st.metric(  # Merender metrik survival rate agen RL beserta standar deviasinya.
            f"Survival {rl_label}",  # Menetapkan judul metrik survival rate dengan nama agen RL.
            f"{rl_mean.get('survive', 0.0) * 100:.2f}%",  # Menampilkan rata-rata persentase survival rate.
            delta=f"±{rl_std.get('survive', 0.0) * 100:.2f}%",  # Menampilkan standar deviasi survival rate antar seed.
            delta_color="off",  # Menjaga warna teks delta tetap netral.
        )
    with c2:  # Membuka kolom KPI kedua untuk skor gizi akhir.
        st.metric(  # Merender metrik skor gizi akhir rata-rata beserta standar deviasinya.
            "Skor Gizi Akhir",  # Menetapkan judul metrik skor gizi akhir.
            f"{rl_mean.get('gizi_akhir', 0.0):.1f} / 100",  # Menampilkan rata-rata skor gizi akhir dari 100.
            delta=f"±{rl_std.get('gizi_akhir', 0.0):.2f}",  # Menampilkan standar deviasi skor gizi akhir.
            delta_color="off",  # Menjaga warna teks delta tetap netral.
        )
    with c3:  # Membuka kolom KPI ketiga untuk sisa uang akhir bulan.
        st.metric(  # Merender metrik sisa uang akhir rata-rata beserta standar deviasinya.
            "Sisa Uang Akhir",  # Menetapkan judul metrik sisa uang akhir.
            fmt_idr(rl_mean.get("sisa_uang", 0.0)),  # Memformat rata-rata sisa uang akhir ke Rupiah.
            delta=f"±{fmt_idr(rl_std.get('sisa_uang', 0.0))}",  # Memformat standar deviasi sisa uang ke Rupiah.
            delta_color="off",  # Menjaga warna teks delta tetap netral.
        )
    with c4:  # Membuka kolom KPI keempat untuk rata-rata kejadian puasa.
        st.metric(  # Merender metrik rata-rata puasa per bulan beserta nilai return RL.
            "Rata-rata Puasa",  # Menetapkan judul metrik rata-rata puasa.
            f"{rl_mean.get('puasa', 0.0):.2f}x / bulan",  # Menampilkan rata-rata frekuensi puasa per episode.
            delta=f"Return {rl_mean.get('return', 0.0):.2f}",  # Menampilkan rata-rata return RL sebagai keterangan pendamping.
            delta_color="off",  # Menjaga warna teks delta tetap netral.
        )

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)  # Menambahkan spasi vertikal sebelum grafik komparasi strategi.
    x_labels = [_format_policy_short_label(str(lbl)) for lbl in df_comp["Strategi / Policy"]]  # Mengubah seluruh nama strategi menjadi label dua baris untuk sumbu X.
    col_l, col_r = st.columns(2, gap="medium")  # Membagi area grafik detail menjadi dua kolom sejajar.

    with col_l:  # Membuka kolom kiri untuk grafik Survival Rate dan Skor Gizi Akhir per strategi.
        fig_surv = go.Figure()  # Membuat objek Figure Plotly untuk perbandingan survival dan gizi antar strategi.
        fig_surv.add_trace(  # Menambahkan trace batang Survival Rate tiap strategi.
            go.Bar(  # Membuat seri batang Survival Rate.
                name="Survival Rate (%)",  # Menetapkan nama seri pada legenda.
                x=x_labels,  # Memetakan label ringkas strategi ke sumbu X.
                y=df_comp["Survival Rate (%)"],  # Memetakan persentase survival rate ke sumbu Y.
                marker_color=[PALETTE["primary"] if r else PALETTE["teal"] for r in df_comp["is_rl"]],  # Menyorot batang RL dengan hijau primer dan baseline dengan warna teal.
                customdata=df_comp["Strategi / Policy"],  # Menyertakan nama lengkap strategi untuk tooltip hover.
                hovertemplate="%{customdata}<br>Survival: %{y:.1f}%<extra></extra>",  # Menentukan format tooltip nilai survival.
            )
        )
        fig_surv.add_trace(  # Menambahkan trace batang Skor Gizi Akhir tiap strategi.
            go.Bar(  # Membuat seri batang Skor Gizi Akhir.
                name="Skor Gizi Akhir",  # Menetapkan nama seri pada legenda.
                x=x_labels,  # Memetakan label ringkas strategi ke sumbu X.
                y=df_comp["Skor Gizi Akhir"],  # Memetakan skor gizi akhir ke sumbu Y.
                marker_color=PALETTE["warning"],  # Memberi warna kuning-amber untuk batang Skor Gizi Akhir.
                opacity=0.85,  # Mengatur sedikit transparansi pada batang Skor Gizi Akhir.
                customdata=df_comp["Strategi / Policy"],  # Menyertakan nama lengkap strategi untuk tooltip hover.
                hovertemplate="%{customdata}<br>Skor Gizi: %{y:.1f}/100<extra></extra>",  # Menentukan format tooltip skor gizi.
            )
        )
        fig_surv.update_layout(  # Mengatur judul, pengelompokan batang, margin, dan legenda grafik kiri.
            title=dict(  # Menetapkan judul grafik Survival Rate dan Skor Gizi Akhir.
                text="Survival Rate (%) & Skor Gizi Akhir",  # Menetapkan teks judul grafik.
                font=dict(size=15, color=PALETTE["text"]),  # Mengatur ukuran dan warna huruf judul.
                y=0.96,  # Memposisikan judul di bagian atas area grafik.
                yanchor="top",  # Menetapkan jangkar vertikal judul ke atas.
            ),
            barmode="group",  # Menampilkan kedua batang metrik berdampingan per strategi.
            barcornerradius=6,  # Memberikan sudut membulat pada batang.
            bargap=0.24,  # Mengatur jarak antar kelompok strategi.
            bargroupgap=0.08,  # Mengatur jarak antar batang dalam satu strategi.
            height=370,  # Menetapkan tinggi grafik sebesar 370 piksel.
            margin=dict(l=12, r=12, t=78, b=20),  # Mengatur margin di sekitar area plot.
            paper_bgcolor="rgba(0,0,0,0)",  # Membuat latar belakang luar grafik transparan.
            plot_bgcolor="rgba(0,0,0,0)",  # Membuat latar belakang area plot transparan.
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),  # Menempatkan legenda secara horizontal di atas plot.
            font=dict(family="Plus Jakarta Sans, Inter, sans-serif", color=PALETTE["text"]),  # Menetapkan font standar aplikasi.
        )
        fig_surv.update_xaxes(showgrid=False, tickangle=0, automargin=True)  # Mengatur label sumbu X tetap horizontal dan tidak terpotong.
        fig_surv.update_yaxes(range=[0, 108], showgrid=True, gridcolor=PALETTE["border"], zeroline=False)  # Mengatur rentang sumbu Y dari 0 sampai 108 dengan garis grid horizontal.
        st.plotly_chart(fig_surv, width="stretch")  # Merender grafik Survival Rate dan Skor Gizi Akhir ke kolom kiri.

    with col_r:  # Membuka kolom kanan untuk grafik batang bertumpuk proporsi pilihan tier.
        fig_tier = go.Figure()  # Membuat objek Figure Plotly untuk grafik proporsi pilihan tier.
        tier_cols = [  # Mendefinisikan pasangan nama kolom persentase tier dan warnanya.
            ("Darurat (%)", TIER_STYLES[0]["color"]),  # Seri Tier 0 Mode Darurat.
            ("Warteg (%)", TIER_STYLES[1]["color"]),  # Seri Tier 1 Mode Warteg.
            ("Sehat / Sultan (%)", TIER_STYLES[2]["color"]),  # Seri Tier 2 Mode Sehat / Sultan.
        ]
        for col_name, color in tier_cols:  # Mengiterasi ketiga kolom tier untuk ditumpuk dalam diagram batang.
            fig_tier.add_trace(  # Menambahkan satu lapisan tier ke diagram batang bertumpuk.
                go.Bar(  # Membuat seri batang satu tier makanan.
                    name=col_name.replace(" (%)", ""),  # Menggunakan nama tier tanpa satuan persen sebagai label legenda.
                    x=x_labels,  # Memetakan label ringkas strategi ke sumbu X.
                    y=df_comp[col_name],  # Memetakan persentase pemakaian tier ke sumbu Y.
                    marker_color=color,  # Memberi warna batang sesuai palet tier masing-masing.
                    customdata=df_comp["Strategi / Policy"],  # Menyertakan nama lengkap strategi untuk tooltip.
                    hovertemplate=f"%{{customdata}}<br>{col_name}: %{{y:.1f}}%<extra></extra>",  # Menentukan format tooltip persentase tier.
                )
            )
        fig_tier.update_layout(  # Mengatur tata letak batang bertumpuk dan legenda grafik kanan.
            title=dict(  # Menetapkan judul grafik proporsi pilihan tier.
                text="Proporsi Pilihan Tier per Strategi (%)",  # Menetapkan teks judul grafik kanan.
                font=dict(size=15, color=PALETTE["text"]),  # Mengatur ukuran dan warna huruf judul.
                y=0.96,  # Memposisikan judul di tepi atas area grafik.
                yanchor="top",  # Menetapkan jangkar vertikal judul ke atas.
            ),
            barmode="stack",  # Menumpuk ketiga seri tier agar total mendekati 100 persen per strategi.
            barcornerradius=5,  # Memberikan sudut membulat pada segmen batang.
            bargap=0.28,  # Mengatur jarak antar batang strategi.
            height=370,  # Menyamakan tinggi grafik dengan grafik sebelah kiri.
            margin=dict(l=12, r=12, t=78, b=20),  # Menyamakan margin dengan grafik sebelah kiri.
            paper_bgcolor="rgba(0,0,0,0)",  # Membuat latar belakang luar transparan.
            plot_bgcolor="rgba(0,0,0,0)",  # Membuat latar belakang plot transparan.
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),  # Menempatkan legenda horizontal di atas plot.
            font=dict(family="Plus Jakarta Sans, Inter, sans-serif", color=PALETTE["text"]),  # Menetapkan font standar aplikasi.
        )
        fig_tier.update_xaxes(showgrid=False, tickangle=0, automargin=True)  # Menjaga label sumbu X tetap horizontal dan otomatis menyesuaikan margin.
        fig_tier.update_yaxes(range=[0, 105], showgrid=True, gridcolor=PALETTE["border"], zeroline=False)  # Mengatur sumbu Y dari 0 sampai 105 persen.
        st.plotly_chart(fig_tier, width="stretch")  # Merender grafik proporsi pilihan tier ke kolom kanan.

    st.markdown("#### Tabel Komparasi Lengkap")  # Menampilkan subjudul bagian tabel komparasi metrik lengkap.
    table_df = df_comp.drop(columns=["key", "is_rl"]).copy()  # Menghapus kolom bantu internal dan menyalin DataFrame untuk ditampilkan.
    for col in ["Survival Rate (%)", "Skor Gizi Akhir", "Darurat (%)", "Warteg (%)", "Sehat / Sultan (%)"]:  # Mengiterasi kolom berbasis persentase dan skor gizi.
        table_df[col] = table_df[col].round(2)  # Membulatkan nilai kolom menjadi dua angka di belakang koma.
    table_df["Return Rata-rata"] = table_df["Return Rata-rata"].round(2)  # Membulatkan nilai return rata-rata ke dua desimal.
    table_df["Rata-rata Puasa"] = table_df["Rata-rata Puasa"].round(2)  # Membulatkan nilai rata-rata puasa ke dua desimal.
    table_df["Sisa Uang Akhir (Rp)"] = table_df["Sisa Uang Akhir (Rp)"].round(0).astype(int)  # Membulatkan sisa uang akhir menjadi integer Rupiah.

    st.dataframe(table_df, width="stretch", hide_index=True)  # Merender tabel komparasi lengkap tanpa indeks baris.

    per_seed = results.get("rl_per_seed", [])  # Mengambil daftar metrik evaluasi masing-masing seed dari results.json.
    best_seed_idx = exp_meta["best_seed"] if exp_meta is not None else (  # Menentukan indeks seed terbaik dari metadata atau dari return tertinggi per_seed.
        max(range(len(per_seed)), key=lambda i: float(per_seed[i].get("return", float("-inf"))))
        if per_seed
        else None  # Mengembalikan None jika daftar per_seed kosong.
    )
    if per_seed:  # Memeriksa apakah data rincian evaluasi per seed tersedia.
        with st.expander("Rincian Evaluasi Per Seed", expanded=False):  # Membuat bagian lipat untuk melihat metrik tiap seed.
            seed_rows = [  # Menyusun daftar baris rincian metrik untuk masing-masing seed.
                {
                    "Seed": i,  # Menyertakan indeks nomor seed.
                    "Status": "Terbaik" if i == best_seed_idx else "-",  # Menandai seed peraih performa terbaik dengan label Terbaik.
                    "Survival Rate (%)": round(float(s.get("survive", 0.0)) * 100.0, 2),  # Menghitung persentase survival rate seed ke-i.
                    "Return": round(float(s.get("return", 0.0)), 2),  # Membulatkan return evaluasi seed ke-i.
                    "Skor Gizi Akhir": round(float(s.get("gizi_akhir", 0.0)), 2),  # Membulatkan skor gizi akhir seed ke-i.
                    "Sisa Uang (Rp)": int(round(float(s.get("sisa_uang", 0.0)))),  # Membulatkan sisa uang seed ke-i ke integer.
                    "Rata-rata Puasa": round(float(s.get("puasa", 0.0)), 2),  # Membulatkan rata-rata kejadian puasa seed ke-i.
                }
                for i, s in enumerate(per_seed)  # Mengiterasi setiap kamus hasil seed beserta nomor indeksnya.
            ]
            st.dataframe(pd.DataFrame(seed_rows), width="stretch", hide_index=True)  # Merender tabel rincian evaluasi per seed tanpa indeks baris.

    if exp_meta is not None and exp_meta.get("has_demo"):  # Memeriksa apakah eksperimen memiliki berkas contoh rollout demo_episode.txt.
        demo_text = load_demo_episode_text(exp_meta["exp_id"])  # Membaca isi berkas demo_episode.txt secara aman melalui backend.
        if demo_text:  # Memeriksa apakah teks contoh rollout berhasil dimuat dan tidak kosong.
            with st.expander(f"Contoh Rollout 1 Episode (`{exp_meta['exp_id']}/demo_episode.txt`)", expanded=False):  # Membuat bagian lipat untuk pratinjau log rollout 1 episode.
                lines = demo_text.strip().splitlines()  # Memecah teks rollout menjadi daftar baris untuk mengambil ringkasan akhir.
                if lines:  # Memeriksa apakah daftar baris tidak kosong.
                    st.caption(f"Ringkasan akhir: `{lines[-1]}`")  # Menampilkan baris terakhir sebagai ringkasan cepat hasil rollout.
                st.code(demo_text, language="text")  # Menampilkan seluruh isi teks contoh rollout dalam blok kode.


def render_benchmark_view() -> None:  # Mendefinisikan fungsi perender utama untuk Tab 3 Benchmark RL vs Baseline.
    """Render Tab 3: Multi-Experiment RL vs Baseline Benchmark."""
    single_results = load_benchmark_results()  # Memuat satu results.json utama sebagai pemeriksaan awal ketersediaan data benchmark.
    if not single_results or (not single_results.get("baseline") and not single_results.get("rl_mean")):  # Memeriksa apakah data benchmark tidak ditemukan atau tidak lengkap.
        _render_empty_benchmark_state()  # Menampilkan tampilan keadaan kosong beserta perintah CLI pelatihan.
        return  # Menghentikan rendering tab benchmark lebih awal.

    bundle = load_all_experiments_benchmark()  # Memuat ringkasan seluruh folder eksperimen di bawah direktori models/.
    summary_rows = bundle.get("summary_rows") or []  # Mengambil daftar baris ringkasan lintas eksperimen.

    if summary_rows:  # Memeriksa apakah tersedia data rekap multi-eksperimen yang dapat dibandingkan.
        filtered_rows = _render_cross_experiment_section(bundle)  # Merender bagian rekap lintas eksperimen dan mengambil baris yang lolos filter.
        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)  # Menambahkan spasi vertikal sebelum bagian inspeksi detail satu eksperimen.
        st.markdown("#### Inspeksi Detail Eksperimen vs 5 Baseline")  # Menampilkan subjudul bagian inspeksi detail eksperimen.
        candidates = filtered_rows or summary_rows  # Menggunakan daftar eksperimen terfilter atau seluruh eksperimen jika filter kosong.
        cand_ids = [r["exp_id"] for r in candidates]  # Mengumpulkan daftar ID eksperimen kandidat untuk dropdown pemilih.
        by_id = bundle["by_id"]  # Mengambil kamus lookup metadata eksperimen berdasarkan exp_id.

        default_exp = (  # Menentukan eksperimen bawaan yang dipilih pertama kali pada dropdown inspeksi detail.
            "ppo-pinaltyStreak-eventsOff"
            if "ppo-pinaltyStreak-eventsOff" in cand_ids
            else (
                "ppo-entCoef0.002-pinaltyStreak-eventsOn"
                if "ppo-entCoef0.002-pinaltyStreak-eventsOn" in cand_ids
                else cand_ids[0]  # Mengambil kandidat pertama jika kedua eksperimen prioritas tidak ada di daftar.
            )
        )
        if st.session_state.get("bench_detail_exp") not in cand_ids:  # Memastikan nilai terpilih di session_state masih termasuk kandidat aktif.
            st.session_state["bench_detail_exp"] = default_exp  # Mengatur ulang pilihan detail ke eksperimen bawaan yang valid.

        selected_id = st.selectbox(  # Merender dropdown untuk memilih satu eksperimen guna dilihat detailnya.
            "Pilih Eksperimen Detail",  # Menetapkan label dropdown pemilih eksperimen detail.
            options=cand_ids,  # Mengisi opsi dengan ID eksperimen kandidat.
            format_func=lambda eid: f"{eid} — {by_id[eid]['label']}",  # Memformat tampilan dropdown dengan ID dan label deskriptif eksperimen.
            key="bench_detail_exp",  # Menetapkan kunci session_state dropdown detail eksperimen.
        )
        selected_meta = by_id[selected_id]  # Mengambil metadata lengkap untuk eksperimen yang dipilih pengguna.
        _render_experiment_detail(selected_meta["results"], exp_meta=selected_meta)  # Merender detail grafik dan tabel perbandingan untuk eksperimen terpilih.
    else:  # Menangani kondisi ketika hanya ditemukan satu berkas results.json tanpa struktur folder eksperimen.
        _render_experiment_detail(single_results, exp_meta=None)  # Merender detail dari results.json tunggal yang tersedia.

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)  # Menambahkan spasi vertikal sebelum bagian panduan legenda di bawah tab.
    with st.expander("Panduan 3 Tier Menu & Cara Agen RL Menyeimbangkan Budget", expanded=False):  # Membuat bagian lipat berisi panduan cara kerja 3 tier dan sinyal agen RL.
        st.markdown(build_agent_legend_html(), unsafe_allow_html=True)  # Merender HTML legenda tiga tier dan tiga sinyal keputusan RL.
