# Simulator & Pengatur Budget Makan ("Survive Akhir Bulan")

Aplikasi simulasi agen *Reinforcement Learning* (RL) dan dashboard interaktif Streamlit untuk menyusun strategi makan anak kos selama 30 hari agar tetap kenyang, sehat, dan tidak kehabisan uang sebelum akhir bulan.

## Fitur Utama & Pendukung Dashboard

1. **Live Simulator (`Tab 1`):**
   - Input uang saku bulanan (`Rp 500.000` sampai `Rp 2.500.000`), target kesehatan minimum (`50` sampai `90`), dan pola makan harian (`2x` atau `3x` sehari).
   - Menjalankan simulasi 30 hari secara *real-time* (`Simulasikan 1 Bulan`) maupun bertahap (`+1 Makan`, `+1 Hari`) memakai agen `MaskablePPO`, `Rule Pace-Gizi`, strategi statis, atau mode bermain manual (`action_masks()`).
   - Grafik garis saldo uang harian vs skor kesehatan, kartu menu harian beserta makronutrisi (`Karbohidrat`, `Protein`, `Lemak`), tabel log harian, dan ringkasan kelulusan akhir bulan.
2. **Analitik & Log Bulanan (`Tab 2`):** Distribusi penggunaan tier (`Mode Darurat`, `Mode Warteg`, `Mode Sehat / Sultan`, `Puasa`), grafik pengeluaran vs perubahan gizi harian, filter log lengkap, dan unduh log ke berkas CSV.
3. **Benchmark RL vs Baseline (`Tab 3`):** Perbandingan performa `MaskablePPO` melawan strategi *baseline* (`rule_pace_gizi`, `random`, `always_0`, `always_1`, `always_2`) dari `models/results.json`.
4. **Penjelajah Katalog Menu (`Tab 4`):** Pencarian dan filter `331` menu siap makan Indonesia pada `data/menu_catalog_clean.csv` berdasarkan nama, tier, harga, kandungan protein, dan pasangan nasi putih.

## Struktur Direktori

```text
Tugas-Besar-ML/
├── .streamlit/config.toml        # Tema terang Fresh Nutri-Bento
├── data/
│   ├── raw_dataset.csv           # Dataset gizi mentah (TKPI / Kaggle)
│   └── menu_catalog_clean.csv    # Katalog bersih v4 (331 menu, 12 kolom)
├── models/
│   ├── ppo_seed0.zip             # Bobot MaskablePPO terlatih (CPU)
│   └── results.json              # Ringkasan evaluasi RL vs 5 baseline
├── notebooks/                    # Notebook EDA dan dokumentasi katalog
├── src/
│   ├── env.py                    # Custom Gymnasium environment (SurviveAkhirBulanEnv)
│   ├── train.py                  # Pipeline pelatihan & evaluasi PPO / Monte-Carlo
│   ├── app.py                    # Titik masuk dashboard Streamlit
│   ├── backend/                  # Adapter inferensi & state manager simulasi
│   └── ui/                       # Modul komponen antarmuka & styling CSS
└── requirements.txt              # Daftar pustaka RL + Streamlit + Plotly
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

### 4. Uji Environment & Pelatihan Ulang (Opsional)

```powershell
# Smoke test environment & 5 strategi baseline
.\.venv\Scripts\python.exe src/env.py

# Pelatihan ulang PPO atau Monte-Carlo (menyimpan hasil ke folder models/)
.\.venv\Scripts\python.exe src/train.py --algo ppo --timesteps 600000 --seeds 3 --out models
```
