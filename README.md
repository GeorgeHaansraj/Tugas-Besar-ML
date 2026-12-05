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
