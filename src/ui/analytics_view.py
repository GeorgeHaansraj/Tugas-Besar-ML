"""
Tab 2: Monthly Analytics & Log view (MVP full meal log + supporting charts & CSV export).
"""  # Mendokumentasikan modul Tab 2 untuk analitik bulanan, grafik ringkasan, dan ekspor log CSV.
from __future__ import annotations  # Mengaktifkan penundaan evaluasi anotasi tipe Python.

import html  # Mengimpor modul html untuk melakukan escaping teks sebelum dirender sebagai HTML.

import pandas as pd  # Mengimpor pandas untuk mengolah data log langkah dan agregat harian.
import plotly.graph_objects as go  # Mengimpor Plotly Graph Objects untuk membuat diagram donat, batang, dan garis.
from plotly.subplots import make_subplots  # Mengimpor make_subplots untuk membuat grafik dua sumbu vertikal.
import streamlit as st  # Mengimpor Streamlit untuk merender komponen tata letak, grafik, dan unduhan CSV.

try:  # Memulai blok impor dari namespace src.backend dan src.ui saat dijalankan dari root.
    from src.backend import (  # Mengimpor kelas state dan fungsi agregasi log dari backend.
        SimulationState,  # Mengimpor dataclass penyimpan state simulasi aktif.
        build_end_summary,  # Mengimpor fungsi penyusun ringkasan akhir bulan dan status kelulusan.
        daily_dataframe,  # Mengimpor fungsi pengagregasi langkah simulasi per hari.
        history_dataframe,  # Mengimpor fungsi konversi riwayat langkah menjadi DataFrame terstruktur.
    )
    from src.ui.components import (  # Mengimpor pembangun timeline event dan helper ikon tier.
        build_event_timeline_html,  # Mengimpor pembangun strip HTML riwayat event acak.
        render_icon_img,  # Mengimpor fungsi perender tag <img> ikon SVG.
        tier_icon_name,  # Mengimpor fungsi pemeta tier atau status puasa ke nama ikon SVG.
    )
    from src.ui.styles import MACROS, PALETTE, STATUS_TONES, TIER_STYLES, fmt_idr  # Mengimpor palet warna, gaya tier, dan pemformat Rupiah.
except ImportError:  # Menangani impor relatif ketika modul dijalankan dari dalam folder src.
    from backend import (  # Mengimpor fungsi backend melalui namespace backend.
        SimulationState,  # Mengimpor dataclass state simulasi.
        build_end_summary,  # Mengimpor penyusun ringkasan akhir bulan.
        daily_dataframe,  # Mengimpor fungsi agregasi DataFrame harian.
        history_dataframe,  # Mengimpor fungsi pengonversi riwayat menjadi DataFrame.
    )
    from ui.components import (  # Mengimpor komponen UI melalui namespace ui.
        build_event_timeline_html,  # Mengimpor pembangun timeline event.
        render_icon_img,  # Mengimpor perender tag <img> ikon.
        tier_icon_name,  # Mengimpor pemeta ikon tier.
    )
    from ui.styles import MACROS, PALETTE, STATUS_TONES, TIER_STYLES, fmt_idr  # Mengimpor token gaya melalui namespace ui.


def _render_tier_donut(summary: dict) -> None:  # Mendefinisikan fungsi perender diagram donat distribusi pilihan tier makan.
    tc = summary["tier_counts"]  # Mengambil kamus jumlah porsi per tier dari ringkasan simulasi.
    labels = ["Mode Darurat", "Mode Warteg", "Mode Sehat / Sultan", "Puasa"]  # Menentukan label kategori untuk setiap irisan diagram donat.
    values = [tc["darurat"], tc["warteg"], tc["sultan"], tc["puasa"]]  # Mengambil nilai jumlah porsi masing-masing kategori tier.
    colors = [  # Menyusun daftar warna irisan donat agar konsisten dengan TIER_STYLES.
        TIER_STYLES[0]["color"],  # Warna untuk Mode Darurat.
        TIER_STYLES[1]["color"],  # Warna untuk Mode Warteg.
        TIER_STYLES[2]["color"],  # Warna untuk Mode Sehat / Sultan.
        TIER_STYLES["skip"]["color"],  # Warna untuk kategori Puasa.
    ]

    fig = go.Figure(  # Membuat objek Figure Plotly untuk diagram donat distribusi tier.
        data=[  # Mengisi daftar trace dengan satu objek Pie berlubang tengah.
            go.Pie(  # Membuat diagram pai donat untuk proporsi pilihan tier.
                labels=labels,  # Menetapkan label kategori irisan donat.
                values=values,  # Menetapkan jumlah porsi tiap kategori.
                hole=0.62,  # Mengatur ukuran lubang tengah agar berbentuk diagram donat.
                sort=False,  # Mempertahankan urutan kategori sesuai daftar labels.
                textinfo="percent",  # Menampilkan nilai persentase langsung pada irisan donat.
                marker=dict(colors=colors, line=dict(color=PALETTE["surface"], width=2)),  # Mengatur warna irisan dan garis pemisah putih antar irisan.
                hovertemplate="%{label}: %{value} porsi (%{percent})<extra></extra>",  # Menentukan format tooltip saat kursor diarahkan ke irisan.
            )
        ]
    )
    fig.update_layout(  # Mengatur tata letak, judul, margin, dan legenda diagram donat.
        title=dict(text="Distribusi Pilihan Tier", font=dict(size=15, color=PALETTE["text"])),  # Menetapkan judul grafik donat.
        height=310,  # Menetapkan tinggi grafik sebesar 310 piksel.
        margin=dict(l=8, r=8, t=42, b=8),  # Mengatur margin di sekeliling kanvas grafik.
        paper_bgcolor="rgba(0,0,0,0)",  # Membuat latar belakang luar grafik transparan.
        plot_bgcolor="rgba(0,0,0,0)",  # Membuat latar belakang area plot transparan.
        legend=dict(orientation="h", yanchor="top", y=-0.06, xanchor="center", x=0.5),  # Menempatkan legenda secara horizontal di bagian bawah grafik.
        font=dict(family="Plus Jakarta Sans, Inter, sans-serif", color=PALETTE["text"]),  # Menetapkan jenis huruf dan warna teks grafik.
    )
    st.plotly_chart(fig, width="stretch")  # Merender diagram donat Plotly ke kolom Streamlit secara responsif.


def _render_daily_spending_chart(df_daily: pd.DataFrame) -> None:  # Mendefinisikan fungsi perender grafik pengeluaran harian versus perubahan gizi bersih.
    fig = make_subplots(specs=[[{"secondary_y": True}]])  # Membuat kanvas grafik dengan dua sumbu Y untuk Rupiah dan skor dGizi.
    fig.add_trace(  # Menambahkan trace diagram batang untuk pengeluaran belanja harian.
        go.Bar(  # Membuat seri batang total pengeluaran harian.
            x=df_daily["day"],  # Memetakan sumbu X ke nomor hari simulasi.
            y=df_daily["total_spent"],  # Memetakan sumbu Y kiri ke total pengeluaran harian.
            name="Pengeluaran Harian (Rp)",  # Menetapkan nama seri pada legenda.
            marker_color=PALETTE["teal"],  # Memberi warna teal pada batang pengeluaran.
            opacity=0.88,  # Mengatur sedikit transparansi pada batang pengeluaran.
            hovertemplate="Hari %{x}<br>Belanja: Rp%{y:,.0f}<extra></extra>",  # Menentukan format tooltip nilai belanja per hari.
        ),
        secondary_y=False,  # Mengikat seri batang pengeluaran ke sumbu Y utama sebelah kiri.
    )
    fig.add_trace(  # Menambahkan trace garis dan titik untuk perubahan skor gizi bersih harian.
        go.Scatter(  # Membuat seri garis perubahan gizi harian.
            x=df_daily["day"],  # Memetakan sumbu X ke nomor hari simulasi.
            y=df_daily["net_health_delta"],  # Memetakan sumbu Y kanan ke total dGizi harian.
            name="Perubahan Gizi Harian (dGizi)",  # Menetapkan nama seri dGizi pada legenda.
            mode="lines+markers",  # Menampilkan garis sekaligus titik penanda tiap hari.
            line=dict(color=PALETTE["primary"], width=2.4),  # Mengatur warna hijau primer dan ketebalan garis dGizi.
            marker=dict(size=5, color=PALETTE["primary"]),  # Mengatur ukuran dan warna titik penanda harian.
            hovertemplate="Hari %{x}<br>Net dGizi: %{y:+.0f}<extra></extra>",  # Menentukan format tooltip nilai perubahan gizi bersih.
        ),
        secondary_y=True,  # Mengikat seri garis dGizi ke sumbu Y sekunder sebelah kanan.
    )
    fig.add_hline(y=0, line_dash="dot", line_color=PALETTE["border"], line_width=1.2, secondary_y=True)  # Menambahkan garis acuan nol pada sumbu dGizi agar surplus dan defisit gizi terlihat jelas.

    fig.update_layout(  # Mengatur judul, tinggi, radius sudut batang, dan tata letak legenda grafik harian.
        title=dict(  # Menetapkan konfigurasi judul grafik pengeluaran harian.
            text="Pengeluaran Harian vs Net dGizi",  # Menetapkan teks judul grafik.
            font=dict(size=15, color=PALETTE["text"]),  # Mengatur ukuran dan warna huruf judul.
            y=0.96,  # Memposisikan judul di bagian atas area grafik.
            yanchor="top",  # Menetapkan jangkar vertikal judul ke tepi atas.
        ),
        height=330,  # Menetapkan tinggi grafik sebesar 330 piksel.
        barcornerradius=6,  # Memberikan sudut membulat pada ujung batang pengeluaran.
        margin=dict(l=10, r=10, t=72, b=16),  # Mengatur ruang margin atas untuk judul dan legenda horizontal.
        paper_bgcolor="rgba(0,0,0,0)",  # Membuat latar belakang luar grafik transparan.
        plot_bgcolor="rgba(0,0,0,0)",  # Membuat latar belakang area plot transparan.
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),  # Menempatkan legenda secara horizontal di atas area plot.
        font=dict(family="Plus Jakarta Sans, Inter, sans-serif", color=PALETTE["text"]),  # Menetapkan font standar aplikasi pada grafik.
    )
    fig.update_xaxes(title_text="Hari", showgrid=False, zeroline=False)  # Mengatur label sumbu X dan menyembunyikan garis grid vertikal.
    fig.update_yaxes(  # Mengatur tampilan sumbu Y kiri untuk satuan mata uang Rupiah.
        title_text="Pengeluaran (Rp)",  # Menetapkan label sumbu Y kiri.
        secondary_y=False,  # Menerapkan pengaturan ke sumbu Y utama.
        showgrid=True,  # Menampilkan garis bantu horizontal pada sumbu pengeluaran.
        gridcolor=PALETTE["border"],  # Menetapkan warna garis grid sesuai token border.
        tickprefix="Rp",  # Menambahkan awalan Rp pada label angka sumbu Y.
        tickformat=",.0f",  # Memformat angka sumbu Y dengan pemisah ribuan tanpa desimal.
    )
    fig.update_yaxes(title_text="Net dGizi", secondary_y=True, showgrid=False, zeroline=False)  # Mengatur label sumbu Y kanan untuk nilai dGizi tanpa grid tambahan.
    st.plotly_chart(fig, width="stretch")  # Merender grafik pengeluaran dan dGizi ke Streamlit secara responsif.


def _dominant_day_tier(row: pd.Series) -> tuple[object, str]:  # Mendefinisikan helper penentu tier dominan dan kode hurufnya untuk satu hari.
    """Select the dominant tier key and short letter symbol for one simulated day."""
    d_cnt = int(row.get("darurat_count", 0))  # Mengambil jumlah porsi Mode Darurat pada hari tersebut.
    w_cnt = int(row.get("warteg_count", 0))  # Mengambil jumlah porsi Mode Warteg pada hari tersebut.
    s_cnt = int(row.get("sultan_count", 0))  # Mengambil jumlah porsi Mode Sehat/Sultan pada hari tersebut.
    p_cnt = int(row.get("puasa_count", 0))  # Mengambil jumlah slot puasa pada hari tersebut.
    candidates = [  # Menyusun daftar kandidat berisi (jumlah, prioritas seri, kunci gaya, kode huruf).
        (w_cnt, 3, 1, "W"),  # Memberi prioritas tie-break tertinggi pada Mode Warteg.
        (s_cnt, 2, 2, "S"),  # Memberi prioritas tie-break kedua pada Mode Sehat/Sultan.
        (d_cnt, 1, 0, "D"),  # Memberi prioritas tie-break ketiga pada Mode Darurat.
        (p_cnt, 0, "skip", "P"),  # Memberi prioritas tie-break terendah pada status Puasa.
    ]
    _, _, key, symbol = max(candidates, key=lambda item: (item[0], item[1]))  # Memilih tier dengan jumlah terbanyak dan prioritas tie-break tertinggi.
    return key, symbol  # Mengembalikan kunci TIER_STYLES dan simbol huruf satu karakter.


def _render_monthly_tier_calendar(df_daily: pd.DataFrame, n_days: int) -> None:  # Mendefinisikan fungsi perender kalender mini 30 hari berdasarkan tier dominan harian.
    """Render 30-Day Meal Tier Grid (#5) using color + FigCraft SVG icons + short text codes."""
    st.markdown("#### Kalender Mini 30 Hari (Tier Dominan Harian)")  # Menampilkan subjudul bagian kalender mini 30 hari.
    day_lookup = {int(r["day"]): r for _, r in df_daily.iterrows()} if not df_daily.empty else {}  # Mengindeks baris agregat harian berdasarkan nomor hari untuk akses cepat.

    legend_items = [  # Menyiapkan daftar item legenda kode huruf, ikon SVG, dan gaya warna kalender.
        ("D: Darurat", "tier-darurat", TIER_STYLES[0]),  # Entri legenda untuk Mode Darurat.
        ("W: Warteg", "tier-warteg", TIER_STYLES[1]),  # Entri legenda untuk Mode Warteg.
        ("S: Sultan", "tier-sultan", TIER_STYLES[2]),  # Entri legenda untuk Mode Sehat/Sultan.
        ("P: Puasa", "tier-puasa", TIER_STYLES["skip"]),  # Entri legenda untuk status Puasa.
    ]
    legend_parts = []  # Menyiapkan daftar potongan HTML untuk baris legenda kalender.
    for text_lbl, icon_name, style in legend_items:  # Mengiterasi setiap item legenda tier.
        icon_html = render_icon_img(icon_name, size=16, alt="")  # Merender ikon SVG berukuran 16 piksel untuk item legenda.
        legend_parts.append(  # Menambahkan blok HTML satu item legenda ke daftar legend_parts.
            f'<span style="display:inline-flex;align-items:center;gap:6px;">'  # Membuka wrapper inline-flex untuk ikon dan label legenda.
            f'{icon_html}<span style="color:{style["text"]};">{html.escape(text_lbl)}</span></span>'  # Menyisipkan ikon beserta label berwarna sesuai tier.
        )
    legend_parts.append(  # Menambahkan keterangan penanda hari yang belum disimulasikan ke legenda.
        f'<span style="color:{PALETTE["text_muted"]};">- : Belum disimulasikan</span>'  # Menampilkan teks keterangan tanda strip untuk hari menunggu.
    )

    cells: list[str] = []  # Menyiapkan daftar elemen sel HTML untuk setiap hari dari 1 sampai n_days.
    for day_num in range(1, int(n_days) + 1):  # Mengiterasi seluruh nomor hari kalender simulasi.
        row = day_lookup.get(day_num)  # Mencari data agregat untuk hari ke-day_num.
        if row is None:  # Memeriksa apakah hari tersebut belum disimulasikan.
            tip = html.escape(f"Hari {day_num}: belum disimulasikan", quote=True)  # Menyusun teks tooltip untuk sel hari yang belum berjalan.
            cells.append(  # Menambahkan sel kalender berstatus menunggu ke daftar cells.
                f'<div class="fnb-cal-cell" title="{tip}" '  # Membuka kotak sel kalender dengan tooltip.
                f'style="background:{PALETTE["surface_alt"]};color:{PALETTE["text_muted"]};">'  # Memberi warna abu-abu netral untuk hari yang belum berjalan.
                f'<div style="display:flex;justify-content:space-between;font-size:11px;font-weight:700;">'  # Membuka baris atas sel berisi nomor hari dan tanda strip.
                f'<span>H{day_num}</span><span>-</span></div>'  # Menampilkan kode hari dan penanda belum disimulasikan.
                f'<div style="font-size:11px;">Menunggu</div></div>'  # Menampilkan label status Menunggu dan menutup sel.
            )
            continue  # Melanjutkan ke hari berikutnya karena hari ini belum memiliki data.

        dom_key, symbol = _dominant_day_tier(row)  # Menentukan kunci tier dominan dan kode huruf untuk hari ke-day_num.
        style = TIER_STYLES[dom_key]  # Mengambil skema warna untuk tier dominan hari tersebut.
        icon_name = tier_icon_name(dom_key if isinstance(dom_key, int) else None, skipped=(dom_key == "skip"))  # Mengambil nama ikon SVG tier dominan atau puasa.
        icon_html = render_icon_img(icon_name, size=16, alt="") if icon_name else ""  # Merender ikon SVG berukuran 16 piksel untuk sel kalender.

        kiriman = float(row.get("event_kiriman", 0.0) or 0.0)  # Mengambil nominal event kiriman uang pada hari itu.
        pengeluaran = float(row.get("event_pengeluaran", 0.0) or 0.0)  # Mengambil nominal event pengeluaran mendadak pada hari itu.
        event_tag = ""  # Menyiapkan penanda teks event singkat di pojok sel kalender.
        if kiriman > 0:  # Memeriksa apakah hari ini menerima kiriman uang.
            event_tag = f'<span style="font-size:10px;font-weight:700;color:{PALETTE["text"]};">+Rp</span>'  # Menampilkan penanda +Rp pada pojok kanan sel.
        elif pengeluaran > 0:  # Memeriksa apakah hari ini mengalami pengeluaran mendadak.
            event_tag = f'<span style="font-size:10px;font-weight:700;color:{PALETTE["text"]};">-Rp</span>'  # Menampilkan penanda -Rp pada pojok kanan sel.

        spent = float(row.get("total_spent", 0.0) or 0.0)  # Mengambil total pengeluaran uang pada hari itu.
        net_dg = float(row.get("net_health_delta", 0.0) or 0.0)  # Mengambil perubahan skor gizi bersih pada hari itu.
        tip = html.escape(  # Menyusun dan meng-escape teks tooltip ringkasan harian untuk atribut title.
            f"Hari {day_num}: {style['label']} | Belanja {fmt_idr(spent)} | Net dGizi {net_dg:+.0f}",  # Memformat ringkasan tier, total belanja, dan dGizi harian.
            quote=True,  # Mengaktifkan escaping tanda kutip untuk atribut HTML.
        )
        cells.append(  # Menambahkan markup sel kalender terisi ke daftar cells.
            f'<div class="fnb-cal-cell" title="{tip}" '  # Membuka kotak sel kalender dengan tooltip ringkasan harian.
            f'style="background:{style["bg"]};color:{style["text"]};border-color:{style["color"]};">'  # Mewarnai latar, teks, dan garis tepi sel sesuai tier dominan.
            f'<div style="display:flex;justify-content:space-between;align-items:center;font-size:11px;font-weight:700;">'  # Membuka baris atas sel untuk nomor hari dan tag event.
            f'<span>H{day_num}</span>{event_tag}</div>'  # Menampilkan label hari dan penanda event bila ada.
            f'<div style="display:flex;align-items:center;gap:6px;font-size:12px;font-weight:700;">'  # Membuka baris bawah sel untuk ikon, simbol huruf, dan dGizi.
            f'{icon_html}<span>{html.escape(symbol)} &bull; {net_dg:+.0f}</span></div></div>'  # Menampilkan ikon tier, kode huruf, dan net dGizi harian.
        )

    st.markdown(  # Merender legenda dan grid kalender 30 hari ke halaman Streamlit.
        f'<div class="fnb-cal-legend">{"".join(legend_parts)}</div>'  # Menggabungkan seluruh item legenda kalender.
        f'<div class="fnb-cal-grid">{"".join(cells)}</div>',  # Menggabungkan seluruh sel hari menjadi grid responsif.
        unsafe_allow_html=True,  # Mengizinkan rendering HTML kalender kustom di Streamlit.
    )


def render_analytics_view(state: SimulationState) -> None:  # Mendefinisikan fungsi perender utama untuk Tab 2 Analitik & Log Bulanan.
    """Render Tab 2: Monthly Analytics, Charts, Full Meal Log, and CSV Download."""
    df_hist = history_dataframe(state)  # Mengambil DataFrame riwayat langkah dari state simulasi saat ini.
    if df_hist.empty:  # Memeriksa apakah simulasi belum dijalankan sama sekali.
        st.markdown(  # Menampilkan kartu status kosong saat belum ada data analitik.
            f"""
            <div class="fnb-card" style="text-align:center;padding:30px 20px;">
                <div style="font-size:18px;font-weight:700;color:{PALETTE['text']};">
                    Belum ada data analitik bulanan
                </div>
                <div style="font-size:14px;color:{PALETTE['text_muted']};margin-top:6px;">
                    Jalankan simulasi di tab <strong>Live Simulator</strong> terlebih dahulu untuk melihat
                    grafik pengeluaran, distribusi tier, dan log lengkap harian.
                </div>
            </div>
            """,
            unsafe_allow_html=True,  # Mengizinkan rendering HTML kartu keadaan kosong.
        )
        return  # Menghentikan rendering tab analitik karena belum ada data langkah.

    summary = build_end_summary(state)  # Menghitung ringkasan metrik, rata-rata nutrisi, dan status kelulusan bulan ini.
    bg, fg = STATUS_TONES.get(summary["status_tone"], (PALETTE["surface"], PALETTE["text"]))  # Memilih pasangan warna banner sesuai nada status kelulusan.

    st.markdown(  # Merender banner status analitik bulan ini di bagian atas tab.
        f'<div class="fnb-card" style="background:{bg};border-radius:24px;">'  # Membuka kartu banner status analitik berwarna semantik.
        f'<div style="font-size:12px;font-weight:700;letter-spacing:0.04em;color:{fg};text-transform:uppercase;">'  # Membuka baris subjudul progres jumlah hari.
        f'Status Analitik Bulan Ini ({summary["days_completed"]} dari {state.config.n_days} Hari)</div>'  # Menampilkan jumlah hari yang telah disimulasikan dari total hari.
        f'<div style="font-size:22px;font-weight:700;color:{PALETTE["text"]};margin-top:4px;">'  # Membuka baris judul status kelulusan.
        f'{html.escape(summary["status_label"])}</div>'  # Menyisipkan label status kelulusan yang sudah di-escape.
        f'<div style="font-size:14px;color:{PALETTE["text"]};margin-top:6px;line-height:20px;max-width:70ch;">'  # Membuka paragraf teks rekomendasi.
        f'{html.escape(summary["recommendation"])}</div></div>',  # Menyisipkan teks rekomendasi yang sudah di-escape dan menutup kartu.
        unsafe_allow_html=True,  # Mengizinkan rendering HTML banner status.
    )

    event_html = build_event_timeline_html(df_hist, state.config.enable_events)  # Menyusun strip HTML riwayat event acak jika ada.
    if event_html:  # Memeriksa apakah strip event menghasilkan konten untuk ditampilkan.
        st.markdown(event_html, unsafe_allow_html=True)  # Merender strip riwayat event acak di bawah banner status.

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)  # Menambahkan spasi vertikal tipis sebelum baris metrik KPI.
    m1, m2, m3, m4 = st.columns(4, gap="medium")  # Membagi baris KPI utama menjadi empat kolom sejajar.
    with m1:  # Membuka kolom metrik pertama untuk total pengeluaran.
        st.metric("Total Pengeluaran", fmt_idr(summary["total_spent"]))  # Menampilkan total pengeluaran makan dalam format Rupiah.
    with m2:  # Membuka kolom metrik kedua untuk sisa uang akhir.
        st.metric("Sisa Uang Akhir", fmt_idr(summary["sisa_uang"]))  # Menampilkan sisa saldo uang akhir dalam format Rupiah.
    with m3:  # Membuka kolom metrik ketiga untuk skor kesehatan akhir.
        st.metric(  # Merender metrik skor kesehatan akhir beserta selisih targetnya.
            "Skor Kesehatan Akhir",  # Menetapkan judul kartu metrik.
            f"{summary['gizi_akhir']:.0f} / 100",  # Menampilkan skor gizi terkini dari skala 100.
            delta=f"Target {summary['target_gizi_min']:.0f}/100",  # Menampilkan keterangan target skor kesehatan.
            delta_color="off",  # Mematikan pewarnaan otomatis delta agar tetap netral.
        )
    with m4:  # Membuka kolom metrik keempat untuk rata-rata energi dan makro per porsi.
        st.metric(  # Merender metrik rata-rata kalori dan makronutrisi per porsi.
            "Rata-rata per Porsi",  # Menetapkan judul metrik rata-rata nutrisi.
            f"{summary['avg_calories']:.0f} kkal",  # Menampilkan rata-rata kalori per porsi terkonsumsi.
            delta=f"Protein {summary['avg_proteins']:.1f} g | Karbo {summary['avg_carbohydrate']:.1f} g",  # Menampilkan ringkasan rata-rata protein dan karbohidrat.
            delta_color="off",  # Menjaga warna teks delta tetap netral.
        )

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)  # Menambahkan spasi vertikal sebelum baris dua grafik utama.
    c_left, c_right = st.columns([1.0, 1.45], gap="medium")  # Membagi tata letak dua kolom untuk diagram donat dan grafik harian.
    with c_left:  # Membuka kolom kiri untuk diagram donat distribusi tier.
        _render_tier_donut(summary)  # Merender diagram donat proporsi pilihan tier.
    with c_right:  # Membuka kolom kanan untuk grafik pengeluaran dan dGizi harian.
        df_daily = daily_dataframe(state)  # Mengagregasi DataFrame riwayat langkah per hari.
        _render_daily_spending_chart(df_daily)  # Merender grafik batang dan garis pengeluaran harian vs net dGizi.

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)  # Menambahkan spasi vertikal sebelum kalender mini 30 hari.
    _render_monthly_tier_calendar(df_daily, state.config.n_days)  # Merender kalender mini 30 hari berdasarkan tier dominan harian.

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)  # Menambahkan spasi vertikal sebelum bagian rata-rata makronutrisi.
    st.markdown("#### Rata-rata Makronutrisi per Porsi Terkonsumsi")  # Menampilkan subjudul bagian kartu makronutrisi.
    mc1, mc2, mc3 = st.columns(3, gap="medium")  # Membagi baris kartu makronutrisi menjadi tiga kolom sejajar.
    macro_cards = [  # Menyusun daftar spesifikasi kartu untuk karbohidrat, protein, dan lemak.
        (mc1, "Karbohidrat", summary["avg_carbohydrate"], MACROS["carbs"]),  # Spesifikasi kartu rata-rata karbohidrat.
        (mc2, "Protein", summary["avg_proteins"], MACROS["protein"]),  # Spesifikasi kartu rata-rata protein.
        (mc3, "Lemak", summary["avg_fat"], MACROS["fat"]),  # Spesifikasi kartu rata-rata lemak.
    ]
    for col, label, val, color in macro_cards:  # Mengiterasi ketiga kartu makronutrisi.
        with col:  # Membuka kolom Streamlit untuk masing-masing makronutrisi.
            st.markdown(  # Merender kartu nilai rata-rata makronutrisi beserta titik penanda warnanya.
                f"""
                <div class="fnb-card" style="padding:14px 18px;">
                    <div style="display:flex;align-items:center;gap:8px;font-size:13px;font-weight:600;color:{PALETTE['text_muted']};">
                        <span style="width:10px;height:10px;border-radius:9999px;background:{color};display:inline-block;"></span>
                        {label}
                    </div>
                    <div class="tabular-nums" style="font-size:22px;font-weight:700;color:{PALETTE['text']};margin-top:4px;">
                        {val:.1f} g
                    </div>
                </div>
                """,
                unsafe_allow_html=True,  # Mengizinkan rendering HTML kartu makronutrisi.
            )

    st.markdown("#### Log Lengkap Langkah Makan & Ekspor CSV")  # Menampilkan subjudul bagian tabel log lengkap dan tombol unduh CSV.
    max_day = max(int(df_hist["day"].max()), 1)  # Menentukan nomor hari maksimum yang sudah dicapai untuk batas slider filter.
    f1, f2, f3 = st.columns([1.4, 1.2, 1.2], gap="medium")  # Membagi baris filter log menjadi tiga kolom.
    with f1:  # Membuka kolom pertama untuk kotak pencarian nama menu.
        search_menu = st.text_input(  # Merender input pencarian substring nama menu pada log.
            "Cari nama menu pada log",  # Menetapkan label input pencarian log.
            value="",  # Mengatur nilai awal input pencarian menjadi kosong.
            placeholder="Contoh: tempe, ayam, mie",  # Menampilkan contoh kata kunci pencarian.
            key="analytics_search_menu",  # Menetapkan kunci session_state widget pencarian log.
        )
    with f2:  # Membuka kolom kedua untuk filter pilihan tier pada log.
        tier_filter = st.multiselect(  # Merender multiselect filter kategori tier makan dan puasa.
            "Filter Tier",  # Menetapkan label filter tier log.
            options=["Mode Darurat", "Mode Warteg", "Mode Sehat / Sultan", "Puasa"],  # Menentukan seluruh pilihan kategori tier dan puasa.
            default=["Mode Darurat", "Mode Warteg", "Mode Sehat / Sultan", "Puasa"],  # Memilih semua kategori secara bawaan.
            key="analytics_tier_filter",  # Menetapkan kunci session_state widget filter tier log.
        )
    with f3:  # Membuka kolom ketiga untuk filter rentang hari log.
        if max_day > 1:  # Memeriksa apakah simulasi sudah berjalan lebih dari 1 hari untuk merender slider.
            day_range = st.slider(  # Merender slider pemilih rentang hari awal dan akhir.
                "Rentang Hari",  # Menetapkan label slider rentang hari.
                min_value=1,  # Menetapkan batas minimum hari ke-1.
                max_value=max_day,  # Menetapkan batas maksimum sesuai hari terakhir simulasi.
                value=(1, max_day),  # Menetapkan rentang awal mencakup seluruh hari yang telah berjalan.
                key="analytics_day_range",  # Menetapkan kunci session_state widget rentang hari.
            )
        else:  # Menangani kondisi ketika simulasi baru berjalan pada hari pertama.
            day_range = (1, 1)  # Menetapkan rentang hari tetap pada hari ke-1.
            st.caption("Menampilkan Hari 1")  # Menampilkan teks keterangan karena baru terdapat satu hari.

    filtered = df_hist[  # Menyaring riwayat langkah sesuai pilihan tier dan rentang hari.
        df_hist["tier_name"].isin(tier_filter)
        & (df_hist["day"] >= day_range[0])
        & (df_hist["day"] <= day_range[1])  # Memastikan hari berada di dalam batas atas rentang terpilih.
    ]
    if search_menu.strip():  # Memeriksa apakah pengguna mengisi kata kunci pencarian nama menu.
        filtered = filtered[  # Menyaring baris log yang nama menunya mengandung kata kunci tanpa regex.
            filtered["name"].str.contains(search_menu.strip(), case=False, na=False, regex=False)  # Mencocokkan substring secara case-insensitive.
        ]

    export_df = pd.DataFrame(  # Membentuk DataFrame log terformat rapi untuk ditampilkan dan diekspor ke CSV.
        {
            "Hari": filtered["day"].astype(int),  # Menyertakan kolom nomor hari dalam integer.
            "Waktu": filtered["slot_label"],  # Menyertakan kolom label waktu makan.
            "Tier": filtered["tier_name"],  # Menyertakan kolom nama tier atau status puasa.
            "Menu Rekomendasi": filtered["name"],  # Menyertakan kolom nama menu yang dikonsumsi.
            "Harga (Rp)": filtered["price"].round(0).astype(int),  # Menyertakan kolom harga bulat dalam Rupiah.
            "Kalori (kkal)": filtered["calories"].round(1),  # Menyertakan kolom kalori satu desimal.
            "Protein (g)": filtered["proteins"].round(1),  # Menyertakan kolom protein satu desimal.
            "Lemak (g)": filtered["fat"].round(1),  # Menyertakan kolom lemak satu desimal.
            "Karbo (g)": filtered["carbohydrate"].round(1),  # Menyertakan kolom karbohidrat satu desimal.
            "dGizi": filtered["health_delta"].round(0).astype(int),  # Menyertakan kolom perubahan skor gizi dalam bilangan bulat.
            "Sisa Saldo (Rp)": filtered["saldo"].round(0).astype(int),  # Menyertakan kolom sisa saldo setelah makan.
            "Skor Gizi": filtered["gizi"].round(0).astype(int),  # Menyertakan kolom skor gizi terkini setelah makan.
        }
    )

    st.caption(f"Menampilkan {len(export_df)} dari {len(df_hist)} langkah makan.")  # Menampilkan jumlah baris log terfilter terhadap total langkah simulasi.
    if export_df.empty:  # Memeriksa apakah hasil filter log kosong.
        st.info("Tidak ada langkah makan yang cocok dengan filter saat ini.")  # Menampilkan informasi saat tidak ada baris yang cocok dengan filter.
    st.dataframe(export_df, width="stretch", hide_index=True, height=360)  # Merender tabel log interaktif setinggi 360 piksel tanpa indeks baris.

    csv_bytes = export_df.to_csv(index=False).encode("utf-8")  # Mengonversi DataFrame log terfilter menjadi bytes CSV ber-encoding UTF-8.
    st.download_button(  # Merender tombol unduh berkas CSV untuk log simulasi.
        label="Unduh Log Simulasi (CSV)",  # Menetapkan label tombol unduh CSV.
        data=csv_bytes,  # Memasukkan data bytes CSV yang akan diunduh pengguna.
        file_name="log_survive_akhir_bulan.csv",  # Menetapkan nama berkas unduhan bawaan.
        mime="text/csv",  # Menetapkan tipe MIME berkas sebagai CSV.
        disabled=export_df.empty,  # Menonaktifkan tombol unduh jika tabel hasil filter kosong.
        key="analytics_download_csv",  # Menetapkan kunci session_state tombol unduh CSV.
    )
