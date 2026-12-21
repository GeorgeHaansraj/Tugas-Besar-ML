# Antarmuka Pengguna (`src/ui`)

Folder ini berisi modul antarmuka aplikasi **Survive Akhir Bulan** yang dibangun dengan Streamlit dan Plotly dalam tema visual **Fresh Nutri-Bento**. Seluruh state simulasi, pemanggilan model, pembacaan katalog, dan data benchmark diambil melalui `src/backend`, sedangkan ikon SVG dan maskot Nori dimuat dari `assets/`.

## Peta Modul UI

```text
src/app.py
  ├── styles.py          (token warna, CSS global, format Rupiah)
  ├── components.py      (loader SVG allowlist dan pembangun komponen HTML)
  ├── sidebar.py         (input parameter dan sinkronisasi st.session_state)
  ├── simulator_view.py  (Tab 1: Live Simulator)
  ├── analytics_view.py  (Tab 2: Analitik & Log Bulanan)
  ├── benchmark_view.py  (Tab 3: Benchmark RL vs Baseline)
  └── catalog_view.py    (Tab 4: Katalog Menu)
```

## Daftar File

| File | Baris | Fungsi Utama |
|---|---:|---|
| `__init__.py` | 1 | Penanda paket Python untuk direktori `src/ui`. |
| `styles.py` | 412 | Mendefinisikan token warna (`PALETTE`, `MACROS`, `TIER_STYLES`, `STATUS_TONES`), string CSS global `_CUSTOM_CSS`, fungsi pemformat mata uang `fmt_idr()`, dan `inject_styles()`. |
| `components.py` | 240 | Memuat ikon SVG dan maskot Nori dari `assets/` sebagai data URI base64 dengan validasi allowlist dan `lru_cache`, serta menyusun HTML untuk kartu asisten Nori, badge `+Nasi Putih`, strip riwayat event, dan legenda 3 tier agen RL. |
| `sidebar.py` | 204 | Merender kontrol sidebar (`render_sidebar`) untuk memilih strategi/agen, varian eksperimen, mode seed, uang saku, target kesehatan, pola makan (2x/3x sehari), gizi awal, serta event acak, sekaligus menjaga sinkronisasi `st.session_state["survive_sim_state"]`. |
| `simulator_view.py` | 817 | Merender Tab 1 **Live Simulator**: hero card sisa saldo & pacing meter, ring skor gizi & makronutrisi, kartu asisten AI Nori, notifikasi event/penyesuaian tier, tombol kontrol otomatis & manual, strip KPI, kartu slot makan harian, grafik tren saldo vs gizi, ringkasan akhir bulan, dan tabel log. |
| `analytics_view.py` | 384 | Merender Tab 2 **Analitik & Log Bulanan**: status analitik bulanan, grafik donat distribusi tier, grafik batang/garis pengeluaran harian vs net dGizi, kalender mini 30 hari, kartu rata-rata makronutrisi, tabel log berfilter, dan tombol unduh CSV. |
| `benchmark_view.py` | 704 | Merender Tab 3 **Benchmark RL vs Baseline**: rekap lintas eksperimen dengan filter event & arsitektur, inspeksi detail satu eksperimen melawan 5 strategi baseline, rincian evaluasi per seed, ekspor CSV, dan pratinjau `demo_episode.txt`. |
| `catalog_view.py` | 168 | Merender Tab 4 **Katalog Menu**: kartu ringkasan jumlah menu dan rata-rata gizi per tier, filter teks, tier, rentang harga, minimal protein, serta filter lauk yang dipasangkan dengan nasi putih. |

## Pola dan Konvensi UI

1. **Sinkronisasi state episode (`STATE_KEY`)**:
   - `sidebar.py` menyimpan instance `SimulationState` di `st.session_state["survive_sim_state"]` dan mereset episode otomatis ketika `_config_signature(config)` berubah atau tombol reset ditekan.
2. **Keamanan HTML dan aset**:
   - Teks dinamis di komponen HTML di-escape memakai `html.escape()`.
   - Pemuatan berkas SVG di `components.py` dibatasi melalui `ALLOWED_ICON_NAMES` dan `ALLOWED_MASCOT_NAMES` serta validasi parent path agar terhindar dari path traversal.
3. **Impor kompatibel ganda**:
   - Setiap modul mendukung impor baik dari root (`src.ui.*`, `src.backend.*`) maupun saat dijalankan langsung dari dalam folder `src/` (`ui.*`, `backend.*`).
