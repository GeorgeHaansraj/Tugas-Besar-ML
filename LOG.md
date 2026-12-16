# Catatan perubahan proyek (Survive Akhir Bulan)

Dokumen ini mencatat riwayat pengerjaan, kontribusi setiap anggota tim, serta perubahan pada repositori `Tugas-Besar-ML` lintas branch.

---

## Ringkasan kontribusi per anggota

| Anggota | Peran | Branch | Status terkini | Artefak utama |
| :--- | :--- | :--- | :--- | :--- |
| **George** (`georgehaansraj`) | Pengelola repo & pelatih RL | `main` | Aktif (template repo & penataan tree) | `README.md`, `data/`, `notebooks/`, `models/README-models.md`, `src/README-src.md` |
| **Sandi** (`Riyan Sandi Prayoga`) | Data & katalog menu | `origin/sandi` | Katalog v4 (331 menu) selesai | `Dataset/raw_dataset.csv`, `Dataset/menu_catalog_clean.csv`, `EDA/01_eda_dan_katalog_menu_v4.ipynb` |
| **Ezra** | Perancang environment & baseline RL | `origin/Ezra` | Baseline `env.py` & `train_baseline.py` selesai | `Tugas-Besar-ML/env.py`, `Tugas-Besar-ML/train_baseline.py`, `requirements.txt` |
| **Andryano** (`cengkooo`) | Frontend & arsitektur Streamlit | `andryano` | Rencana arsitektur & aset referensi UI disiapkan | `md/plan-fe-streamlit.md`, `assets/referensi-design-*.png`, `LOG.md` |
| **Putri** | Anggota tim | `origin/putri` | Masih di commit awal | `README.md` (`cb85b15`) |

---

## Kronologi perubahan (git log & working tree)

### 2026-12-08 (Andryano, branch `andryano`)

**Perubahan lokal belum di-commit (working tree):**
- Memindahkan dokumen rencana frontend dari root ke [md/plan-fe-streamlit.md](md/plan-fe-streamlit.md) (file root `plan-fe-streamlit.md` berstatus `deleted`), lalu melengkapinya dengan bagian sistem desain **Fresh Nutri-Bento**, token palet warna, tipografi, pemetaan komponen dari `assets/`, serta konfigurasi `.streamlit/config.toml` dan `src/ui/styles.py`.
- Menambahkan tiga berkas referensi desain antarmuka pada folder `assets/`:
  - `assets/referensi-design-1.png`
  - `assets/referensi-design-2.png`
  - `assets/referensi-design-3.png`
- Membuat dan mengisi catatan perubahan proyek pada `LOG.md`.

**`b7fbf97` (09:07 +07:00) oleh `cengkooo` (`need review: plan-fe-streamlit.md`):**
- Menyusun rancangan arsitektur frontend Streamlit (`plan-fe-streamlit.md`, 221 baris) mencakup judul dan deskripsi aplikasi, tech stack (`streamlit`, `plotly`, `pandas`, `numpy`, plus integrasi `MaskablePPO` dan fallback `MonteCarlo`), struktur folder target di `src/`, alur data dan kontrak `predict_action()`, spesifikasi UI 4 tab, serta peta jalan pengerjaan fase 1 sampai fase 5.

### 2026-12-07 (George, branch `main`)

**`82082ef` (18:37 +07:00) oleh `georgehaansraj` (`add folder template`):**
- Menambahkan templat folder `models/README-models.md` dan `src/README-src.md` untuk memandu penempatan bobot model terlatih serta berkas kode (`env.py`, `train.py`, `app.py`).

**`41feb97` (18:34 +07:00) oleh `georgehaansraj` (`cleaning tree`):**
- Merapikan struktur repositori ke folder `data/` dan `notebooks/`.
- Memindahkan `Dataset/raw_dataset.csv` ke `data/raw_dataset.csv`.
- Memasukkan `data/menu_catalog_clean.csv` (1.190 baris), `notebooks/01_eda_dan_katalog_menu.ipynb`, `notebooks/eda_katalog_menu_kos.png`, dan `notebooks/README-eda_katalog_menu_kos.md` (berisi dokumentasi skema 331 menu).

### 2026-12-06 (Ezra, branch `origin/Ezra`)

**`2d60686` (21:33 +07:00) oleh `EZRA` (`Upload Baseline`):**
- Menambahkan `.gitignore` dan seluruh modul baseline RL pada direktori `Tugas-Besar-ML/`:
  - `Tugas-Besar-ML/env.py` (305 baris): mengimplementasikan `EnvConfig`, `MenuCatalog`, dan `SurviveAkhirBulanEnv` (1 episode = 30 hari x 3 kali makan = 90 step, ruang aksi `Discrete(3)`, observasi `Box(10,)`, `action_masks()` untuk penyaringan tier sesuai saldo, mekanisme fallback ke tier lebih murah atau puasa, serta opsi event acak kiriman uang dan pengeluaran mendadak).
  - `Tugas-Besar-ML/train_baseline.py` (289 baris): menyediakan training dan evaluasi `MaskablePPO` (`sb3-contrib`) serta tabular *Every-Visit Monte-Carlo Control* (`Discretizer` 520 state) yang dibandingkan dengan 5 baseline non-RL (`random`, `always_0`, `always_1`, `always_2`, `rule_pace_gizi`) pada seed evaluasi `10_000+`, serta ekspor `results.json` dan `demo_episode.txt`.
  - `Tugas-Besar-ML/requirements.txt`: `numpy`, `pandas`, `gymnasium`, `torch`, `stable-baselines3`, `sb3-contrib`.
  - `Tugas-Besar-ML/feature_engineering_survive_akhir_bulan.xlsx` dan `Tugas-Besar-ML/README.md` (menambahkan bagian 6 dan 7 tentang pilihan algoritma dan panduan CLI `train_baseline.py`).
  - Menyertakan salinan `Dataset/raw_dataset.csv`, `Dataset/menu_catalog_clean.csv` (versi 1.190 baris), `EDA/01_eda_dan_katalog_menu.ipynb`, dan `EDA/eda_katalog_menu_kos.png`.

### 2026-12-06 (Sandi, branch `origin/sandi`)

**`ecd29bc` (15:12 +07:00) oleh `RIYAN SANDI PRAYOGA` (`Revise dataset details and data cleaning summary`):**
- Memperbarui `README.md` pada `origin/sandi` untuk merinci kalibrasi domain, aturan blacklist bahan mentah dan bumbu, serta pembagian 3 tier aksi untuk `env.py`.

**`b491888` (15:08 +07:00) oleh `RIYAN SANDI PRAYOGA` (`update data terbaru`):**
- Memperbarui `Dataset/menu_catalog_clean.csv` menjadi **331 menu siap konsumsi** (332 baris termasuk header, 12 kolom dengan tambahan kolom `paired_with_rice`), melakukan simulasi porsi `+ Nasi Putih` (150 g) untuk 224 menu lauk/sayur matang, serta menyaring rentang kalori sekali makan (200 sampai 1.050 kkal).
- Mengunggah notebook pembaruan `EDA/01_eda_dan_katalog_menu_v4.ipynb` dan grafik baru `EDA/eda_katalog_menu_kos.png`.

### 2026-12-05 (Sandi, branch `main` dan `origin/sandi`)

**`5050331` (23:21 +07:00) oleh `RIYAN SANDI PRAYOGA` (`Update README.md with project documentation`):**
- Menambahkan dokumentasi awal dataset, pembersihan data, kamus kolom, dan aturan tier di `README.md`.

**`ceeba97` (23:20 +07:00) oleh `RIYAN SANDI PRAYOGA` (`update hasil eda`):**
- Mengunggah `Dataset/menu_catalog_clean.csv` versi awal (1.189 menu / 1.190 baris, 11 kolom), `EDA/01_eda_dan_katalog_menu.ipynb`, dan `EDA/eda_katalog_menu_kos.png`.

**`24a742a` (22:04 +07:00) oleh `RIYAN SANDI PRAYOGA` (`update dataset`):**
- Memperbarui tautan atau teks pada `README.md`.

**`bedc94a` (22:02 +07:00) oleh `RIYAN SANDI PRAYOGA` (`datset cihuy`):**
- Mengunggah `Dataset/raw_dataset.csv` (1.346 item / 1.347 baris termasuk header).

### 2026-12-04 (Awal repositori)

**`cb85b15` (17:20 +07:00) oleh `georgehaansraj` (`first commit`):**
- Inisialisasi repositori dengan berkas `README.md` berisi judul proyek `# Simulator & Pengatur Budget Makan ("Survive Akhir Bulan")`.
- Menjadi titik awal branch `origin/andryano` dan `origin/putri`.

---

## Catatan sinkronisasi & tindak lanjut

1. **Ketidaksinkronan dataset pada `main` dan `origin/Ezra`:**
   - Berkas `data/menu_catalog_clean.csv` pada `main` (dan salinannya di `origin/Ezra`) masih berisi 1.189 menu (11 kolom, tanpa `paired_with_rice`, masih memuat bahan mentah seperti `Akar tonjong segar` dan `Alpukat segar`), sedangkan `notebooks/README-eda_katalog_menu_kos.md` sudah merujuk pada katalog 331 menu (12 kolom) yang berada di `origin/sandi` (`Dataset/menu_catalog_clean.csv`). Katalog 331 menu dari `origin/sandi` perlu disinkronkan ke `data/menu_catalog_clean.csv`.
2. **Integrasi kode RL ke `main/src/`:**
   - `env.py` dan `train_baseline.py` dari `origin/Ezra` belum digabung ke folder `src/` pada `main`, dan jalur bawaan `catalog_path` di `EnvConfig` perlu disesuaikan dari `"Dataset/menu_catalog_clean.csv"` menjadi `"data/menu_catalog_clean.csv"`.
3. **Review rencana frontend (`andryano`):**
   - Rancangan pada `md/plan-fe-streamlit.md` menunggu review tim sebelum implementasi `src/backend/` dan `src/ui/` dimulai.

---

### 2026-12-16 (Andryano, branch `andryano` setelah fast-forward ke `origin/main` `6f4e852`)

- **Sinkronisasi adapter backend (`src/backend/`):**
  - Menambahkan `src/backend/_env_compat.py` agar `inference.py` dan `simulator.py` memprioritaskan modul root `env.py` (penalti streak Tier 0 pada `streak_darurat >= 2`) serta `train_baseline.py` (`net_arch=[64]`, tanpa `RAW_PATTERN`).
  - Menghubungkan 13 folder eksperimen resmi di `models/*/` (PPO `[64]`, Deep PPO `[64, 64]`, Monte-Carlo `.npy`, `results.json`, dan `demo_episode.txt`) lewat `discover_experiments()` dan `resolve_model_artifact()`, termasuk dukungan **Seed Terbaik** (`best`) dan **Ensemble Majority Voting 3-Seed** (`ensemble`).
- **Pembaruan UI & Benchmark Tab 3 (`src/ui/`):**
  - Menambahkan pemilih **Varian Model Eksperimen** dan **Mode Seed Model** di `src/ui/sidebar.py` serta badge model aktif & notice kesesuaian `enable_events` di `src/ui/simulator_view.py`.
  - Meng-upgrade `src/ui/benchmark_view.py` untuk menampilkan rekap lintas 13 eksperimen (filter skenario `Events Off`/`Events On`, filter algoritma, grafik komparasi Plotly, ekspor CSV) dan penampil `demo_episode.txt`.
- **Verifikasi:** `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` lulus seluruh **30 test** (`35.385s`).
- **Fase 6 (Track A Frontend + Backend Cleanup & Cloud Prep):**
  - Menambahkan Fase 6 ke `md/plan-fe-sync-benchmark.md`.
  - Menghapus duplikasi fungsi `_dominant_day_tier` dan `_render_monthly_tier_calendar` di `src/ui/analytics_view.py`.
  - Menambahkan `--extra-index-url https://download.pytorch.org/whl/cpu` di `requirements.txt` untuk kesiapan deploy cloud.
  - Menyinkronkan pohon direktori dan perintah CLI pada `README.md` serta menghapus file *untracked* lama (`src/env.py`, `src/train.py`, `models/ppo_seed0..2.zip`, `models/results.json`).
