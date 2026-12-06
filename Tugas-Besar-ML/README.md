# Dokumentasi Data & Katalog Menu Anak Kos (`menu_catalog_clean.csv`)

**Disusun oleh:** Sandi (Data & Katalog Menu)  
**Untuk:** Tim Proyek ML (*"Survive Akhir Bulan"* — Reinforcement Learning)  
**Repository:** `https://github.com/GeorgeHaansraj/Tugas-Besar-ML.git`

---

## 1. Sumber & Lisensi Dataset
- **Nama Dataset:** Indonesian Food and Drink Nutrition Dataset
- **Sumber:** Kaggle (`https://www.kaggle.com/datasets/anasfikrihanif/indonesian-food-and-drink-nutrition-dataset`)
- **Cakupan Data:** Informasi kandungan makronutrisi (kalori, protein, lemak, karbohidrat) berbagai makanan dan minuman khas Indonesia.
- **Keterbatasan Dataset:** Dataset asli tidak mencantumkan harga jual maupun kategori porsi harian anak kos, sehingga dilakukan tahap pembersihan dan kalibrasi domain (*domain calibration*) agar sesuai dengan skenario simulasi harian mahasiswa di Indonesia.

---

## 2. Ringkasan Pembersihan Data (Data Cleaning)
1. **Standardisasi & Deduplikasi:** Menyeragamkan nama kolom, mengonversi nilai makronutrisi ke tipe numerik, menghapus baris dengan nilai kosong (`NaN`) atau negatif, serta menghapus duplikat nama makanan.
2. **Penyaringan Item Non-Menu:** Menghapus item yang bukan merupakan menu makanan layak konsumsi harian (misalnya air putih/mineral, garam, merica, cuka, penyedap, dan bumbu mentah).
3. **Filtering Outlier Kalori:** Menyaring item pada rentang realistis komponen/porsi makan (`40 kkal` hingga `1.200 kkal`).

---

## 3. Kamus Data (`menu_catalog_clean.csv`)

| Nama Kolom | Tipe Data | Deskripsi / Satuan |
| :--- | :--- | :--- |
| `menu_id` | `string` | ID unik setiap item menu (`MNU_0001`, dst.). |
| `name` | `string` | Nama makanan khas Indonesia. |
| `calories` | `float` | Kandungan energi dalam satuan kilokalori (`kkal`). |
| `proteins` | `float` | Kandungan protein dalam gram (`g`). |
| `fat` | `float` | Kandungan lemak dalam gram (`g`). |
| `carbohydrate` | `float` | Kandungan karbohidrat dalam gram (`g`). |
| `tier_id` | `int` | Kode aksi RL: `0` (Mode Darurat), `1` (Mode Warteg), `2` (Mode Sehat/Sultan). |
| `tier_name` | `string` | Label kategori tier menu anak kos. |
| `estimated_price_idr` | `int` | Estimasi harga realistis per porsi di warung/kosan Indonesia (Rupiah, dibulatkan ke Rp 1.000). |
| `nutrition_score` | `float` | Skor kualitas gizi terkalibrasi (skala `10.0` – `100.0`). |
| `health_delta` | `int` | Dampak langsung terhadap `skor_gizi` di *environment* RL (`-10` s.d. `+10` poin per konsumsi). |

---

## 4. Aturan Kalibrasi Tier & Harga untuk *Environment* RL (`env.py`)

Untuk memudahkan **Ezra** (perancang `env.py`), **George** (pelatih RL), dan **Andryano** (pengembang UI), katalog dikelompokkan menjadi 3 ruang aksi diskrit (*Discrete Action Space* `n=3`):

1. **Action `0` — Mode Darurat (`Rp 8.000 – Rp 12.000`):**
   - **Karakteristik:** Menu murah pengganjal lapar (mi instan, gorengan, kerupuk, bubur polos, olahan karbo sederhana) dengan kandungan protein rendah (`< 10g`) atau skor gizi rendah (`< 46`).
   - **Efek di Environment:** Menghemat saldo secara drastis, tetapi memberikan `health_delta` negatif (`-10` hingga `-3`). Jika dipilih terus-menerus, `skor_gizi` agen akan jatuh di bawah batas aman (*penalty* kesehatan).

2. **Action `1` — Mode Warteg (`Rp 15.000 – Rp 22.000`):**
   - **Karakteristik:** Menu makan standar mahasiswa sehari-hari dengan komposisi kalori dan nutrisi moderat.
   - **Efek di Environment:** Menjaga keseimbangan pengeluaran dan memberikan `health_delta` positif ringan (`+1` hingga `+5`).

3. **Action `2` — Mode Sehat / Sultan (`Rp 25.000 – Rp 38.000`):**
   - **Karakteristik:** Menu padat gizi dan tinggi protein hewani (ayam, ikan, rendang/daging sapi, udang, telur lengkap) dengan `nutrition_score >= 68`.
   - **Efek di Environment:** Memberikan `health_delta` tinggi (`+5` hingga `+10`) untuk memulihkan atau menjaga `skor_gizi` tetap prima, namun menguras saldo paling cepat.

---

## 5. Cara Menggunakan Katalog di `env.py` (Catatan untuk Ezra)
Saat `env.step(action)` dipanggil dengan `action` $\in \{0, 1, 2\}$:
- Ambil sampel acak (atau rata-rata agregat) dari baris `menu_catalog_clean.csv` yang memiliki `tier_id == action`.
- Kurangi `sisa_uang` sebesar `estimated_price_idr`.
- Perbarui `skor_gizi = np.clip(skor_gizi + health_delta, 0, 100)`.
- Gunakan nama menu (`name`) serta detail `calories`, `proteins`, dan `estimated_price_idr` untuk ditampilkan di UI Streamlit milik Andryano sebagai rekomendasi menu harian nyata.

---

## 6. Model Reinforcement Learning di `train_baseline.py`

File [`train_baseline.py`](train_baseline.py) melatih agen RL pada environment [`env.py`](env.py) (`SurviveAkhirBulanEnv`, 1 episode = 30 hari × 3 kali makan = 90 step) dan membandingkannya dengan **5 baseline non-RL** (`random`, `always_0`, `always_1`, `always_2`, dan `rule_pace_gizi`).

Terdapat **2 algoritma RL** yang tersedia di `train_baseline.py`:

1. **MaskablePPO (`--algo ppo`, Model Utama)**
   - **Algoritma:** *Proximal Policy Optimization* (PPO) dengan *Action Masking* dari `sb3-contrib` / `stable-baselines3` (berbasis PyTorch).
   - **Arsitektur & Hyperparameter:** `MlpPolicy` dengan *hidden layer* `[64, 64]`, `n_envs=8` (`DummyVecEnv`), `n_steps=270` (3 episode per env per rollout), `batch_size=720`, `n_epochs=10`, `gamma=0.995`, `gae_lambda=0.95`, `clip_range=0.2`, `ent_coef=0.01`, dan `learning_rate=3e-4`.
   - **Action Masking:** Menggunakan `action_masks()` (dibungkus `safe_action_masks`) untuk menyaring tier makan yang tidak terjangkau oleh `saldo` saat ini. Jika saldo sudah tidak mencukupi tier termurah sekalipun, aksi diarahkan ke tier `0` agar environment memproses kondisi puasa dengan aman.

2. **Tabular Every-Visit Monte-Carlo Control (`--algo mc`, Pembanding / Fallback)**
   - **Algoritma:** *Every-Visit Monte-Carlo Control* tabular (hanya membutuhkan `numpy`, tanpa PyTorch).
   - **Representasi State:** Kelas `Discretizer` memetakan 3 fitur observasi utama (`gizi`, `pace`, `progress`) menjadi total **520 state** diskrit (`8 × 13 × 5`).
   - **Kebijakan & Update:** $\epsilon$-greedy (`eps` turun linear dari `1.0` ke `0.02` pada 70% episode awal) dengan *action masking*, diskon `gamma=0.99`, dan *step-size* `max(0.02, 1 / N[s, a])`.

### Kenapa Memilih MaskablePPO & Monte-Carlo (Bukan Q-Learning TD(0))?
- **Reward tertunda (delayed reward):** Reward akhir bulan (`selamat` / `sakit`) baru muncul ~90 step di akhir episode. Pada uji coba, Q-Learning TD(0) 1-step gagal (`survive 0%`) karena terjebak optimum lokal. *Monte-Carlo return* dan *GAE* pada PPO menyebarkan sinyal reward akhir bulan ke seluruh langkah dalam episode.
- **Ruang aksi & observasi:** Aksi diskrit kecil (3 tier) dengan observasi vektor kontinu 10-dimensi serta dinamika environment yang stokastik membuat *policy-gradient* (PPO + action masking) lebih stabil.
- **Evaluasi fair:** Semua model dan baseline selalu dievaluasi pada seed `10_000+` (`EVAL_SEED0`), terpisah dari seed training (`0, 1, 2, ...`).

---

## 7. Cara Menjalankan `train_baseline.py`

### A. Persiapan Environment (`.venv`)

Jika menggunakan environment virtual `.venv` yang sudah ada di repo (Windows PowerShell):

```powershell
# 1. Aktifkan virtual environment
.\.venv\Scripts\Activate.ps1

# 2. (Opsional, jika belum terpasang di mesin baru) Install dependensi
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

> **Catatan:** Pada Windows tanpa GPU NVIDIA, menginstal `torch` dengan `--index-url https://download.pytorch.org/whl/cpu` jauh lebih ringan dan cepat. Anda juga bisa langsung menjalankan perintah tanpa aktivasi memakai `.\.venv\Scripts\python.exe train_baseline.py ...`.

### B. Contoh Perintah Menjalankan Training

```powershell
# 1. Uji cepat environment (opsional)
python env.py

# 2. Training MaskablePPO penuh (default: 600.000 timesteps, 3 seed, eval 300 episode)
python train_baseline.py --algo ppo

# 3. Uji cepat MaskablePPO + simpan contoh 1 episode (demo_episode.txt)
python train_baseline.py --algo ppo --timesteps 50000 --seeds 1 --n-eval 50 --demo

# 4. Training Monte-Carlo Control (lebih cepat & ringan, tanpa PyTorch)
python train_baseline.py --algo mc --episodes 30000 --seeds 3 --demo

# 5. Variasi skenario katalog & event acak
python train_baseline.py --algo ppo --exclude-raw --enable-events --demo
```

### C. Daftar Argumen CLI `train_baseline.py`

| Argumen | Default | Deskripsi |
| :--- | :--- | :--- |
| `--algo` | `ppo` | Pilihan algoritma RL: `ppo` (MaskablePPO) atau `mc` (Monte-Carlo). |
| `--catalog` | *otomatis* | Path ke `menu_catalog_clean.csv` (otomatis mencari di root atau `Dataset/menu_catalog_clean.csv`). |
| `--timesteps` | `600000` | Total *timesteps* training (khusus `--algo ppo`). |
| `--episodes` | `30000` | Jumlah episode training per seed (khusus `--algo mc`). |
| `--seeds` | `3` | Jumlah seed training independen (`0` sampai `seeds - 1`). |
| `--n-eval` | `300` | Jumlah episode evaluasi per model/baseline (menggunakan seed `10_000+`). |
| `--exclude-raw` | `False` | Jika disertakan, membuang bahan mentah/minyak (`segar\|mentah\|bungkil\|minyak\|lemak\|tepung`). |
| `--enable-events` | `False` | Jika disertakan, mengaktifkan event acak (kiriman uang & pengeluaran mendadak). |
| `--demo` | `False` | Jika disertakan, menyimpan log 1 episode contoh dari model seed `0` ke `demo_episode.txt`. |
| `--out` | `results` | Direktori penyimpanan hasil training dan evaluasi. |

### D. Output yang Dihasilkan

Setelah selesai, seluruh hasil tersimpan di folder `results/` (atau folder sesuai `--out`):
- `ppo_seed{0,1,2}.zip` — bobot model terlatih MaskablePPO (jika `--algo ppo`).
- `qtable_mc_seed{0,1,2}.npy` — Q-table hasil training Monte-Carlo (jika `--algo mc`).
- `results.json` — ringkasan metrik (`return`, `survive`, `gizi_akhir`, `sisa_uang`, `puasa`, proporsi tier `0/1/2`) untuk semua baseline, rata-rata ± std RL, serta per seed.
- `demo_episode.txt` — catatan langkah per makan selama 1 bulan dari model seed pertama (jika `--demo` aktif).
