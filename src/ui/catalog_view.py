"""
Tab 4: Interactive Menu Catalog Explorer consuming data/menu_catalog_clean.csv.
"""  # Mendokumentasikan modul Tab 4 untuk penjelajahan interaktif katalog menu bersih.
from __future__ import annotations  # Mengaktifkan penundaan evaluasi anotasi tipe Python.

import pandas as pd  # Mengimpor pandas untuk menyaring dan menyusun tabel DataFrame tampilan katalog.
import streamlit as st  # Mengimpor Streamlit untuk merender kartu ringkasan, filter input, dan tabel interaktif.

try:  # Memulai blok impor dari namespace src.backend dan src.ui saat dijalankan dari root.
    from src.backend import load_catalog_df  # Mengimpor fungsi pemuat DataFrame katalog menu dari backend.
    from src.ui.components import render_icon_img, render_plus_nasi_pill, tier_icon_name  # Mengimpor helper render ikon tier dan badge +Nasi Putih.
    from src.ui.styles import PALETTE, TIER_STYLES, fmt_idr  # Mengimpor token palet warna, gaya tier, dan pemformat Rupiah.
except ImportError:  # Menangani impor relatif ketika aplikasi dijalankan dari dalam direktori src.
    from backend import load_catalog_df  # Mengimpor loader katalog melalui namespace backend.
    from ui.components import render_icon_img, render_plus_nasi_pill, tier_icon_name  # Mengimpor helper komponen melalui namespace ui.
    from ui.styles import PALETTE, TIER_STYLES, fmt_idr  # Mengimpor token gaya melalui namespace ui.


def render_catalog_view() -> None:  # Mendefinisikan fungsi perender utama untuk Tab 4 Katalog Menu.
    """Render Tab 4: Searchable and filterable student meal catalog explorer."""
    df = load_catalog_df()  # Memuat DataFrame katalog menu bersih yang sudah di-cache oleh backend.
    required_cols = {  # Mendefinisikan himpunan kolom wajib yang harus ada pada CSV katalog.
        "menu_id",  # Kolom ID unik menu makanan.
        "name",  # Kolom nama menu makanan.
        "tier_id",  # Kolom ID numerik tier (0, 1, atau 2).
        "tier_name",  # Kolom label teks nama tier.
        "estimated_price_idr",  # Kolom estimasi harga menu dalam Rupiah.
        "calories",  # Kolom kandungan energi dalam kilokalori.
        "proteins",  # Kolom kandungan protein dalam gram.
        "fat",  # Kolom kandungan lemak dalam gram.
        "carbohydrate",  # Kolom kandungan karbohidrat dalam gram.
        "nutrition_score",  # Kolom skor kualitas gizi menu.
        "health_delta",  # Kolom perubahan skor kesehatan akibat menu tersebut.
    }
    if df.empty or not required_cols.issubset(set(df.columns)):  # Memeriksa apakah katalog kosong atau kehilangan salah satu kolom wajib.
        st.info("Katalog menu belum tersedia, kosong, atau format kolom tidak sesuai.")  # Menampilkan pesan informatif jika katalog tidak siap ditampilkan.
        return  # Menghentikan rendering tab katalog lebih awal.

    st.markdown("#### Ringkasan Katalog per Tier")  # Menampilkan subjudul bagian kartu ringkasan katalog per tier.
    cols = st.columns(3, gap="medium")  # Membagi tata letak menjadi tiga kolom sejajar untuk Tier 0, 1, dan 2.
    for tid, col in zip((0, 1, 2), cols):  # Mengiterasi pasangan ID tier dan kolom Streamlit-nya.
        sub = df[df["tier_id"] == tid]  # Menyaring baris katalog khusus untuk tier ke-tid.
        style = TIER_STYLES[tid]  # Mengambil gaya warna dan label untuk tier ke-tid.
        with col:  # Membuka konteks kolom untuk merender kartu ringkasan tier ini.
            if sub.empty:  # Memeriksa apakah tidak ada item menu pada tier tersebut.
                detail_html = (  # Menyusun keterangan kosong jika tier belum memiliki item.
                    f"<div style='font-size:13px;color:{PALETTE['text_muted']};margin-top:6px;'>"  # Membuka elemen teks keterangan item kosong.
                    f"Belum ada item pada tier ini.</div>"  # Menampilkan pesan belum ada item di tier ini.
                )
            else:  # Menyusun statistik harga, kalori, protein, dan rentang dGizi jika item tersedia.
                detail_html = (  # Membentuk blok HTML statistik rata-rata tier.
                    f"<div class='tabular-nums' style='font-size:13px;color:{PALETTE['text_muted']};margin-top:6px;line-height:20px;'>"  # Membuka wadah statistik berangka tabular.
                    f"Rata-rata harga: <strong style='color:{PALETTE['text']};'>{fmt_idr(sub['estimated_price_idr'].mean())}</strong><br>"  # Menampilkan rata-rata harga menu di tier ini.
                    f"Kalori: {sub['calories'].mean():.0f} kkal &bull; Protein: {sub['proteins'].mean():.1f} g<br>"  # Menampilkan rata-rata kalori dan protein menu di tier ini.
                    f"dGizi: {int(sub['health_delta'].min()):+d} s.d. {int(sub['health_delta'].max()):+d}"  # Menampilkan rentang perubahan skor gizi dari nilai minimum ke maksimum.
                    f"</div>"  # Menutup wadah statistik rata-rata tier.
                )
            t_icon_key = tier_icon_name(tid, skipped=False)  # Mengambil nama ikon SVG yang sesuai dengan tier ke-tid.
            t_icon_html = render_icon_img(t_icon_key, size=24, alt="") if t_icon_key else ""  # Merender tag <img> ikon tier berukuran 24 piksel.
            st.markdown(  # Merender kartu ringkasan tier ke halaman Streamlit.
                f'<div class="fnb-card" style="padding:16px 18px;">'  # Membuka kartu ringkasan bergaya Fresh Nutri-Bento.
                f'<div style="display:flex;align-items:center;gap:8px;">{t_icon_html}'  # Menampilkan baris ikon dan badge nama tier.
                f'<span class="fnb-pill" style="background:{style["bg"]};color:{style["text"]};">'  # Membuka badge pill nama tier.
                f'Tier {tid}: {style["label"]}</span></div>'  # Menampilkan nomor dan label nama tier.
                f'<div class="tabular-nums" style="font-size:24px;font-weight:800;color:{PALETTE["text"]};margin-top:10px;">'  # Membuka baris angka jumlah menu per tier.
                f'{len(sub)} menu</div>'  # Menampilkan total jumlah item menu pada tier ini.
                f'{detail_html}</div>',  # Menyisipkan blok detail statistik dan menutup kartu tier.
                unsafe_allow_html=True,  # Mengizinkan rendering HTML kartu kustom di Streamlit.
            )

    st.markdown("#### Cari & Filter Menu")  # Menampilkan subjudul bagian pencarian dan penyaringan menu.
    f1, f2, f3, f4 = st.columns([1.4, 1.3, 1.2, 1.0], gap="medium")  # Membagi baris kontrol filter menjadi empat kolom proporsional.
    with f1:  # Membuka kolom pertama untuk kotak pencarian nama menu.
        query = st.text_input(  # Merender input teks pencarian nama makanan.
            "Cari nama makanan",  # Menetapkan label input pencarian.
            value="",  # Mengatur teks pencarian awal ke string kosong.
            placeholder="Contoh: nasi, soto, telur, ayam",  # Memberikan contoh kata kunci pencarian.
            key="cat_search",  # Menetapkan kunci session_state widget pencarian katalog.
        )
    with f2:  # Membuka kolom kedua untuk filter pilihan tier.
        tier_names = [TIER_STYLES[0]["label"], TIER_STYLES[1]["label"], TIER_STYLES[2]["label"]]  # Menyusun daftar nama ketiga tier untuk pilihan multiselect.
        selected_tiers = st.multiselect(  # Merender kontrol multiselect filter tier menu.
            "Filter Tier",  # Menetapkan label filter tier.
            options=tier_names,  # Mengisi pilihan dengan ketiga label tier.
            default=tier_names,  # Memilih seluruh tier secara bawaan saat tab dibuka.
            key="cat_tier_filter",  # Menetapkan kunci session_state widget filter tier.
        )
    with f3:  # Membuka kolom ketiga untuk slider rentang harga.
        min_p = int(df["estimated_price_idr"].min())  # Mengambil harga termurah dari seluruh katalog.
        max_p = int(df["estimated_price_idr"].max())  # Mengambil harga termahal dari seluruh katalog.
        if max_p > min_p:  # Memeriksa apakah terdapat variasi harga sehingga slider rentang valid dirender.
            price_range = st.slider(  # Merender slider rentang harga dalam Rupiah.
                "Rentang Harga (Rp)",  # Menetapkan label slider rentang harga.
                min_value=min_p,  # Menetapkan batas minimum slider harga.
                max_value=max_p,  # Menetapkan batas maksimum slider harga.
                value=(min_p, max_p),  # Menetapkan rentang bawaan mencakup seluruh harga.
                step=1000,  # Menetapkan kelipatan langkah Rp1.000 pada slider.
                key="cat_price_range",  # Menetapkan kunci session_state widget slider harga.
            )
        else:  # Menangani kasus tepi jika seluruh item memiliki harga identik.
            price_range = (min_p, max_p)  # Menetapkan rentang harga tetap tanpa merender slider.
    with f4:  # Membuka kolom keempat untuk slider batas minimal protein.
        max_prot = int(df["proteins"].max()) if not df["proteins"].empty else 0  # Mengambil kandungan protein tertinggi dari katalog.
        if max_prot > 0:  # Memeriksa apakah terdapat item berprotein di atas 0 gram.
            min_protein = st.slider(  # Merender slider filter minimal kandungan protein.
                "Minimal Protein (g)",  # Menetapkan label slider minimal protein.
                min_value=0,  # Menetapkan batas bawah protein ke 0 gram.
                max_value=max_prot,  # Menetapkan batas atas slider sesuai nilai protein tertinggi.
                value=0,  # Mengatur filter bawaan ke 0 gram agar semua menu tampil.
                step=1 if max_prot < 4 else 2,  # Menyesuaikan ukuran langkah slider agar aman untuk dataset kecil.
                key="cat_min_protein",  # Menetapkan kunci session_state widget slider protein.
            )
        else:  # Menangani kondisi ketika nilai protein maksimal adalah nol.
            min_protein = 0  # Menetapkan batas minimal protein ke 0.
            st.caption("Minimal Protein: 0 g")  # Menampilkan keterangan statis ketika seluruh nilai protein nol.

    has_rice_col = "paired_with_rice" in df.columns  # Memeriksa apakah kolom penanda pasangan nasi putih tersedia di DataFrame.
    st.markdown(  # Merender baris keterangan badge +Nasi Putih di atas kotak centang filter.
        f'<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin:4px 0 6px 0;">'  # Membuka baris flex untuk ikon badge dan keterangannya.
        f'{render_plus_nasi_pill()}'  # Menyisipkan badge HTML +Nasi Putih beserta ikon nasinya.
        f'<span style="font-size:12px;color:{PALETTE["text_muted"]};">'  # Membuka teks penjelasan fungsi badge +Nasi Putih.
        f'Menandai lauk atau sayur yang otomatis dipasangkan dengan 150 g Nasi Putih.</span></div>',  # Menjelaskan penambahan 150 gram nasi putih pada lauk atau sayur.
        unsafe_allow_html=True,  # Mengizinkan rendering HTML badge di Streamlit.
    )
    rice_only = st.checkbox(  # Merender kotak centang untuk menyaring hanya menu yang dipasangkan dengan nasi putih.
        "Hanya tampilkan lauk/sayur yang dipasangkan dengan Nasi Putih (+150 g)",  # Menetapkan teks label kotak centang filter nasi.
        value=False,  # Mengatur status awal kotak centang dalam keadaan tidak terpilih.
        disabled=not has_rice_col,  # Menonaktifkan kotak centang jika kolom paired_with_rice tidak ada di CSV.
        key="cat_rice_only",  # Menetapkan kunci session_state widget filter nasi putih.
    )

    filtered = df[  # Menyaring DataFrame katalog berdasarkan tier, rentang harga, dan minimal protein.
        df["tier_name"].isin(selected_tiers)
        & (df["estimated_price_idr"] >= price_range[0])
        & (df["estimated_price_idr"] <= price_range[1])
        & (df["proteins"] >= min_protein)  # Memastikan hanya menu dengan protein >= min_protein yang lolos.
    ]
    if query.strip():  # Memeriksa apakah pengguna mengetikkan kata kunci pencarian nama menu.
        filtered = filtered[  # Menyaring baris yang namanya mengandung kata kunci pencarian tanpa memperhatikan huruf besar/kecil.
            filtered["name"].astype(str).str.contains(query.strip(), case=False, na=False, regex=False)  # Mencocokkan substring literal secara aman tanpa regex.
        ]
    if rice_only and has_rice_col:  # Memeriksa apakah pengguna mengaktifkan filter khusus menu +Nasi Putih.
        filtered = filtered[filtered["paired_with_rice"].astype(bool)]  # Menyaring hanya baris dengan status paired_with_rice bernilai True.

    rice_series = (  # Menyusun kolom teks Ya/Tidak untuk status pasangan nasi putih.
        filtered["paired_with_rice"].map(lambda x: "Ya" if bool(x) else "Tidak")  # Mengubah nilai boolean paired_with_rice menjadi teks Ya atau Tidak.
        if has_rice_col
        else pd.Series(["Tidak"] * len(filtered), index=filtered.index)  # Menggunakan nilai default Tidak jika kolom tidak tersedia.
    )

    display_df = pd.DataFrame(  # Membentuk DataFrame tampilan dengan nama kolom berformat ramah pengguna.
        {
            "ID": filtered["menu_id"],  # Menyertakan ID unik menu.
            "Nama Menu": filtered["name"],  # Menyertakan nama hidangan.
            "Tier": filtered["tier_name"],  # Menyertakan label kategori tier.
            "+ Nasi Putih": rice_series,  # Menyertakan status apakah menu disertai nasi putih.
            "Harga (Rp)": filtered["estimated_price_idr"].astype(int),  # Menyertakan harga estimasi dalam bilangan bulat Rupiah.
            "Kalori (kkal)": filtered["calories"].round(1),  # Menyertakan jumlah kalori dibulatkan satu desimal.
            "Protein (g)": filtered["proteins"].round(1),  # Menyertakan kandungan protein dibulatkan satu desimal.
            "Lemak (g)": filtered["fat"].round(1),  # Menyertakan kandungan lemak dibulatkan satu desimal.
            "Karbo (g)": filtered["carbohydrate"].round(1),  # Menyertakan kandungan karbohidrat dibulatkan satu desimal.
            "Skor Gizi": filtered["nutrition_score"].round(1),  # Menyertakan skor gizi dibulatkan satu desimal.
            "dGizi": filtered["health_delta"].astype(int),  # Menyertakan nilai perubahan skor kesehatan dalam bilangan bulat.
        }
    )

    st.caption(f"Menampilkan {len(display_df)} dari {len(df)} menu siap makan.")  # Menampilkan jumlah menu yang lolos filter dibandingkan total katalog.
    st.dataframe(display_df, width="stretch", hide_index=True, height=400)  # Merender tabel katalog interaktif tanpa indeks baris dengan tinggi tetap 400 piksel.
