# Survive Akhir Bulan

Simulator interaktif berbasis **Reinforcement Learning (RL)** untuk membantu anak kos menyusun strategi makan selama 30 hari dengan anggaran terbatas. Aplikasi dibuat menggunakan Streamlit dan menggunakan katalog menu Indonesia.

## Coba Aplikasinya

Jalankan aplikasi yang sudah dideploy langsung di Streamlit:

**[Buka Survive Akhir Bulan](https://tugas-besar-mlgit-tad4tfstgohvfpmfwjhc6b.streamlit.app/)**

## Fitur

Aplikasi menyediakan empat tab:

1. **Live Simulator** — atur uang saku, target kesehatan, pola makan, skor gizi awal, dan event acak. Jalankan simulasi per langkah, per hari, atau satu bulan penuh; pilih agen PPO, Monte-Carlo, heuristik, strategi baseline, atau bermain manual.
2. **Analitik & Log Bulanan** — tinjau metrik, distribusi tier makanan, pengeluaran dan perubahan gizi harian, kalender simulasi, serta unduh log sebagai CSV.
3. **Benchmark RL vs Baseline** — bandingkan hasil eksperimen PPO dan Monte-Carlo dengan lima strategi baseline melalui ringkasan, filter skenario, metrik per seed, dan ekspor CSV.
4. **Katalog Menu** — cari dan filter katalog berdasarkan nama, tier, rentang harga, protein, dan menu yang dipasangkan dengan nasi putih.

## Teknologi dan Data

- Python, Streamlit, Gymnasium, Stable-Baselines3, dan sb3-contrib (MaskablePPO)
- NumPy, pandas, dan Plotly
- `data/menu_catalog_clean.csv` — katalog menu yang digunakan aplikasi
- `data/raw_dataset.csv` — data gizi sumber
- `models/` — bobot PPO, Q-table Monte-Carlo, dan hasil benchmark eksperimen

## Struktur Repository

```text
.
├── .streamlit/
│   └── config.toml
├── assets/
├── data/
│   ├── menu_catalog_clean.csv
│   └── raw_dataset.csv
├── models/                  # Bobot model baseline dan hasil eksperimen
├── notebooks/               # Notebook EDA dan katalog
├── src/
│   ├── app.py               # Entry point aplikasi Streamlit
│   ├── backend/             # Inference, integrasi environment, dan simulator
│   └── ui/                  # Tampilan simulator, analitik, benchmark, katalog
├── train_baseline.py        # Pelatihan dan evaluasi model
├── env.py                   # Env where's agen train
├── README.md
├── GUIDE.md                 # Guide sheet to apply our deployed app
├── .gitignore               # ignore our privacy work
└── requirements.txt
```

## Menjalankan Secara Lokal (Windows)

Pastikan Python 3.11 dan `uv` sudah terpasang. Dari root repository, buat virtual environment dan pasang dependensi:

```powershell
uv venv --python 3.11 .venv
uv pip install --link-mode=copy --python .venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --link-mode=copy --no-upgrade --python .venv\Scripts\python.exe -r requirements.txt
```

Jalankan aplikasi:

```powershell
.\.venv\Scripts\streamlit.exe run src/app.py
```

Streamlit akan menampilkan alamat lokal aplikasi, umumnya `http://localhost:8501`.

## Pengujian dan Pelatihan

Jalankan test suite:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Contoh melatih PPO dengan tiga seed:

```powershell
.\.venv\Scripts\python.exe train_baseline.py --algo ppo --timesteps 600000 --seeds 3 --out models/ppo-eventsOff
```

Untuk panduan penggunaan website lebih lengkap, lihat [GUIDE.md](GUIDE.md). Rincian eksperimen dan EDA tersedia di folder `md/` dan `notebooks/`.
