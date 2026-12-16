# Simulator & Pengatur Budget Makan ("Survive Akhir Bulan")

Aplikasi simulasi agen *Reinforcement Learning* (RL) dan dashboard interaktif Streamlit untuk menyusun strategi makan anak kos selama 30 hari agar tetap kenyang, sehat, dan tidak kehabisan uang sebelum akhir bulan.

## Fitur Utama & Pendukung Dashboard

1. **Live Simulator (`Tab 1`):**
   - Input uang saku bulanan (`Rp 500.000` sampai `Rp 2.500.000`), target kesehatan minimum (`50` sampai `90`), dan pola makan harian (`2x` atau `3x` sehari).
   - Pemilih varian eksperimen dari folder `models/*/` (otomatis menyesuaikan status *Event Acak*, pilihan eksperimen spesifik, `Seed Terbaik`, atau `Ensemble Majority Voting 3-Seed` khusus PPO).
   - Menjalankan simulasi 30 hari secara *real-time* (`Simulasikan 1 Bulan`) maupun bertahap (`+1 Makan`, `+1 Hari`) memakai agen `MaskablePPO [64]`, `Monte-Carlo Tabular`, `Rule Pace-Gizi`, strategi statis, atau mode bermain manual (`action_masks()`).
   - Grafik garis saldo uang harian vs skor kesehatan, kartu menu harian beserta makronutrisi (`Karbohidrat`, `Protein`, `Lemak`), tabel log harian, dan ringkasan kelulusan akhir bulan.
2. **Analitik & Log Bulanan (`Tab 2`):** Distribusi penggunaan tier (`Mode Darurat`, `Mode Warteg`, `Mode Sehat / Sultan`, `Puasa`), kalender mini 30 hari, grafik pengeluaran vs perubahan gizi harian, filter log lengkap, dan unduh log ke berkas CSV.
3. **Benchmark RL vs Baseline (`Tab 3`):** Rekap lintas 13 konfigurasi eksperimen (`MaskablePPO [64]`, `Deep PPO [64, 64]`, `Monte-Carlo Tabular`) dengan filter `Events Off` / `Events On`, perbandingan melawan 5 strategi *baseline* (`rule_pace_gizi`, `random`, `always_0`, `always_1`, `always_2`), rincian per seed, unduh rekap CSV, serta contoh rollout `demo_episode.txt`.
4. **Penjelajah Katalog Menu (`Tab 4`):** Pencarian dan filter `331` menu siap makan Indonesia pada `data/menu_catalog_clean.csv` berdasarkan nama, tier, harga, kandungan protein, dan pasangan nasi putih.

## Struktur Direktori

```text
Tugas-Besar-ML/
├── .streamlit/config.toml            # Tema terang Fresh Nutri-Bento
├── env.py                            # Custom Gymnasium environment (SurviveAkhirBulanEnv)
├── train_baseline.py                 # Pipeline pelatihan & evaluasi PPO [64] / Monte-Carlo
├── data/
│   ├── raw_dataset.csv               # Dataset gizi mentah (TKPI / Kaggle)
│   └── menu_catalog_clean.csv        # Katalog bersih v4 (331 menu, 12 kolom)
├── models/                           # Hasil Eksperimen 1-3 (13 folder eksperimen + results.json)
├── notebooks/                        # Notebook EDA dan dokumentasi katalog
├── src/
│   ├── app.py                        # Titik masuk dashboard Streamlit
│   ├── backend/
│   │   ├── _env_compat.py            # Jembatan impor ke root env.py & train_baseline.py
│   │   ├── inference.py              # Registri eksperimen, loader ter-cache, PPO/Ensemble/MC
│   │   └── simulator.py              # Pengelola episode, ringkasan, dan loader benchmark/demo
│   └── ui/                           # Modul komponen antarmuka & styling CSS Fresh Nutri-Bento
├── tests/                            # Unit test, UI guardrails, & Streamlit AppTest E2E
└── requirements.txt                  # Daftar pustaka RL (PyTorch CPU) + Streamlit + Plotly
```

## Cara Menjalankan di Lokal (Windows)

Pastikan sudah menginstal `uv` dan Python `3.11` (disarankan menggunakan `.venv` terpisah dari Python sistem).

### 1. Buat lingkungan virtual dan pasang dependensi

```powershell
# Buat virtual environment Python 3.11
uv venv --python 3.11 .venv

# Pasang PyTorch CPU (sesuai environment model terlatih)
uv pip install --link-mode=copy --python .venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cpu

# Pasang sisa pustaka RL dan frontend
uv pip install --link-mode=copy --no-upgrade --python .venv\Scripts\python.exe -r requirements.txt
```

### 2. Aktivasi `.venv` (opsional)

- **PowerShell:** `.\.venv\Scripts\Activate.ps1`
- **Git Bash:** `source .venv/Scripts/activate`
- **CMD:** `.\.venv\Scripts\activate.bat`

### 3. Jalankan Dashboard Streamlit

```powershell
# Jika .venv sudah aktif:
streamlit run src/app.py

# Atau langsung tanpa aktivasi:
.\.venv\Scripts\streamlit.exe run src/app.py
```

Aplikasi akan terbuka pada alamat lokal bawaan Streamlit (umumnya `http://localhost:8501`).

### 4. Uji Environment, Suite Test, & Pelatihan Ulang (Opsional)

```powershell
# Smoke test environment & 5 strategi baseline
.\.venv\Scripts\python.exe env.py

# Jalankan seluruh unit test, UI guardrails, dan Streamlit AppTest E2E
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# Pelatihan ulang PPO atau Monte-Carlo (menyimpan hasil ke folder models/)
.\.venv\Scripts\python.exe train_baseline.py --algo ppo --timesteps 600000 --seeds 3 --out models/ppo-eventsOff
```
